"""Run Inkling's 4-bit (bitsandbytes NF4) MoE experts on GPUs that can't hold them unpacked.

transformers 5.25 can't load Unsloth's NF4-packed 3D expert tensors: it discards them and
re-initialises full-size fp16 experts. Here the experts stay packed. Each expert is a contiguous
slice of the row-major [E, R, C] tensor, so it can be unpacked on its own, and the backward pass
unpacks it again rather than saving full-size weights.
"""
import json
import torch
import torch.nn.functional as F
import bitsandbytes.functional as bnbf
from bitsandbytes.functional import QuantState
from safetensors import safe_open
from huggingface_hub import hf_hub_download

BLOCK = 64


def shrink_expert_init(modeling):
    """Patch the experts class so from_pretrained allocates 1-element placeholders."""
    cls = modeling.Inkling2LoopExperts
    orig = cls.__init__

    def tiny_init(self, config):
        orig(self, config)
        self.gate_up_proj = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.down_proj = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    cls.__init__ = tiny_init


class _Packed:
    """One NF4 3D tensor: packed bytes + fully dequantised absmax, sliceable per expert."""

    def __init__(self, tensors, prefix, device):
        qs_key = [k for k in tensors if k.startswith(prefix + ".quant_state.")][0]
        qs_dict = {k[len(prefix) + 1:]: v for k, v in tensors.items() if k.startswith(prefix + ".")}
        qs = QuantState.from_dict(qs_dict, device=device)
        absmax = qs.absmax
        if qs.nested:
            absmax = bnbf.dequantize_blockwise(qs.absmax, qs.state2) + qs.offset
        assert qs.blocksize == BLOCK and qs.quant_type == "nf4", (qs.blocksize, qs.quant_type)
        self.shape = tuple(qs.shape)  # (E, R, C)
        self.code = qs.code
        self.q = tensors[prefix].to(device)  # uint8 [N/2, 1]
        self.absmax = absmax.float().to(device)
        e, r, c = self.shape
        self.per = r * c
        assert self.per % BLOCK == 0
        del qs_key

    def expert(self, i, dtype=torch.float16):
        e, r, c = self.shape
        q = self.q[i * self.per // 2:(i + 1) * self.per // 2]
        am = self.absmax[i * self.per // BLOCK:(i + 1) * self.per // BLOCK]
        st = QuantState(absmax=am, shape=torch.Size((r, c)), code=self.code, blocksize=BLOCK,
                        quant_type="nf4", dtype=dtype)
        return bnbf.dequantize_4bit(q, st)

    def full(self, dtype=torch.float16):
        st = QuantState(absmax=self.absmax, shape=torch.Size(self.shape), code=self.code, blocksize=BLOCK,
                        quant_type="nf4", dtype=dtype)
        return bnbf.dequantize_4bit(self.q, st)


class _DQLinear(torch.autograd.Function):
    """y = x @ W^T with W unpacked on demand; W is frozen, so only grad wrt x is needed."""

    @staticmethod
    def forward(ctx, x, packed, i):
        ctx.packed, ctx.i = packed, i
        return F.linear(x, packed.expert(i, x.dtype))

    @staticmethod
    def backward(ctx, g):
        return g @ ctx.packed.expert(ctx.i, g.dtype), None, None


class NF4Experts(torch.nn.Module):
    def __init__(self, old, gate_up, down):
        super().__init__()
        self.num_experts = old.num_experts
        self.act_fn = old.act_fn
        self.gate_up, self.down = gate_up, down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit.flatten().tolist():
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            h = _DQLinear.apply(hidden_states[tok], self.gate_up, e)
            g, u = h.chunk(2, dim=-1)
            h = _DQLinear.apply(self.act_fn(g, u), self.down, e)
            out.index_add_(0, tok, (h * top_k_weights[tok, pos, None]).to(out.dtype))
        return out.to(hidden_states.dtype)


def install(model, repo, log=print):
    """Read packed experts from the checkpoint shards and swap them into every layer."""
    idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))["weight_map"]
    layers = model.model.language_model.layers
    by_shard = {}
    for k, f in idx.items():
        if ".mlp.experts." in k:
            by_shard.setdefault(f, []).append(k)
    tensors = {}
    for f, keys in by_shard.items():
        with safe_open(hf_hub_download(repo, f), framework="pt") as sf:
            for k in keys:
                tensors[k] = sf.get_tensor(k)
    for i, layer in enumerate(layers):
        old = layer.mlp.experts
        dev = next(p.device for p in layer.parameters() if p.device.type == "cuda")
        pre = f"model.llm.layers.{i}.mlp.experts"
        sub = {k: v for k, v in tensors.items() if k.startswith(pre + ".")}
        gate_up, down = _Packed(sub, pre + ".gate_up_proj", dev), _Packed(sub, pre + ".down_proj", dev)
        layer.mlp.experts = NF4Experts(old, gate_up, down)
        for k in list(sub):
            tensors.pop(k)
    log(f"installed NF4 experts in {len(layers)} layers")


def selftest(model, log=print):
    """Per-expert slices must equal the same rows of a full unpack."""
    ex = model.model.language_model.layers[0].mlp.experts
    for p in (ex.gate_up, ex.down):
        full = p.full()
        for i in (0, 63, p.shape[0] - 1):
            err = (full[i] - p.expert(i)).abs().max().item()
            assert err == 0, f"slice mismatch expert {i}: {err}"
        log(f"selftest ok {p.shape}, |w| mean {full.float().abs().mean().item():.4f}")
        del full
