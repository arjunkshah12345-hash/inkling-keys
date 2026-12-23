# Inkling Keys — Kaggle kernel (free T4 x2). Teaches Inkling-2-Mini to read the sentence someone
# typed from hand-tracking alone: a per-press classifier guesses letters, Inkling corrects the noisy string.
# Dataset "inkling-keys-data": cfg.json, train.json, test.json, nf4experts.py.
# Flow: load 4-bit model -> base eval (small) -> QLoRA fine-tune (with mid-run checkpoint) -> tuned eval.
import glob, json, os, subprocess, sys, time, random
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
T0 = time.time()
src = os.path.dirname(glob.glob("/kaggle/input/**/cfg.json", recursive=True)[0])
CFG = json.load(open(f"{src}/cfg.json"))
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)
def sh(c): log("$", c); subprocess.run(c, shell=True, check=True)
sh(f"{sys.executable} -m pip install -q transformers==5.25.1 peft==0.18.1 bitsandbytes accelerate")
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
sys.path.insert(0, src)
MODEL = CFG.get("model", "unsloth/Inkling-2-Mini-unsloth-bnb-4bit")
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
GEN = "<|message_model|><|content_text|>"; END = "<|end_message|>"

INSTR = ("Hand-tracking only (no keyboard in view) guessed what someone typed, one character per finger press. "
         "[ab] means the press was a or b, a more likely. Some presses are wrong, missed or phantom.\n\nGuessed: ")
def prompt(e):
    u = INSTR + e.get("hint", e["g1"]) + "\n\nWhat sentence did they type? Reply with the sentence only, lowercase."
    return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, reasoning_effort="none") + GEN

def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(p[j] + 1, c[j-1] + 1, p[j-1] + (ca != cb)))
        p = c
    return p[-1]

sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
ng = torch.cuda.device_count(); log("loading", MODEL, "gpus", ng)
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkmod
from nf4experts import shrink_expert_init, install, selftest
shrink_expert_init(inkmod)
L = "model.language_model"
dm = {f"{L}.embed_tokens": 0, f"{L}.message_input": 0, f"{L}.final_input": 1 % ng, f"{L}.norm": 1 % ng,
      "lm_head": 1 % ng, "logit_softcap": 1 % ng, "model.vision_tower": 1 % ng}
for i in range(24): dm[f"{L}.layers.{i}"] = 0 if i < 12 else 1 % ng
model = AutoModelForImageTextToText.from_pretrained(MODEL, device_map=dm, dtype=torch.float16, ignore_mismatched_sizes=True)
install(model, MODEL, log); selftest(model, log)
# T4s have no native bf16: run the 4-bit layers and leftover bf16 tensors in fp16.
for m in model.modules():
    if hasattr(m, "compute_dtype"):
        m.compute_dtype = torch.float16
        qs = getattr(getattr(m, "weight", None), "quant_state", None)
        if qs is not None: qs.dtype = torch.float16
for t in list(model.parameters()) + list(model.buffers()):
    if t.dtype == torch.bfloat16: t.data = t.data.to(torch.float16)
log("loaded", [f"{torch.cuda.memory_allocated(i)/2**30:.1f}G" for i in range(ng)])
dev = model.get_input_embeddings().weight.device

@torch.no_grad()
def generate(evs, bs, max_new=48):
    model.eval(); outs = []; b = 0
    while b < len(evs):
        enc = tok([prompt(e) for e in evs[b:b+bs]], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        try:
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                               eos_token_id=tok.convert_tokens_to_ids(END), no_repeat_ngram_size=4)
        except torch.OutOfMemoryError:
            if bs == 1: raise
            del enc; torch.cuda.empty_cache(); bs = max(1, bs // 2); log("gen OOM -> bs", bs); continue
        outs += [o.split(END)[0].strip().lower() for o in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)]
        b += len(g); del g, enc
    return outs

def evaluate(name, test):
    t = time.time(); preds = generate(test, CFG["gen_bs"])
    gold = [e["text"] for e in test]
    res = {"cer": sum(lev(p, g) for p, g in zip(preds, gold)) / sum(map(len, gold)),
           "wer": sum(lev(p.split(), g.split()) for p, g in zip(preds, gold)) / sum(len(g.split()) for g in gold),
           "exact": sum(p == g for p, g in zip(preds, gold)) / len(gold), "n": len(gold), "secs": round(time.time() - t)}
    log(name, res)
    for p, g in list(zip(preds, gold))[:4]: log(f"  gold {g!r}\n            pred {p!r}")
    json.dump({"metrics": res, "preds": preds, "gold": gold}, open(f"{OUT}/{name}.json", "w"))
    return res

train = json.load(open(f"{src}/train.json")); test = json.load(open(f"{src}/test.json"))[:CFG["n_test"]]
hc = sum(lev(e["g1"], e["text"]) for e in test) / sum(len(e["text"]) for e in test); log("classifier-only cer", round(hc, 4))
results = {"classifier_cer": hc}
if CFG.get("n_base"): results["base"] = evaluate("base", test[:CFG["n_base"]])

from peft import LoraConfig, get_peft_model
init = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True) if CFG.get("init_adapter") else []
if init:  # warm start from the previous run's corrector
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.path.dirname(init[0]), is_trainable=True); log("warm start from", init[0])
else:
    model = get_peft_model(model, LoraConfig(r=CFG["r"], lora_alpha=2*CFG["r"], target_modules=CFG["targets"], lora_dropout=0.05, task_type="CAUSAL_LM"))
if CFG.get("gc"): model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=0.0)
budget = CFG["train_minutes"] * 60
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30))
random.Random(0).shuffle(train)
tok.padding_side = "right"; step = 0; t_train = time.time(); losses = []; ckpt_done = False
for b in range(0, len(train), CFG["bs"]):
    el = time.time() - t_train
    if el > budget or step >= CFG["max_steps"]: break
    batch = train[b:b+CFG["bs"]]; mb = CFG.get("micro_bs", len(batch)); model.train(); tot = 0.0
    for m in range(0, len(batch), mb):  # gradient accumulation over micro-batches
        part = batch[m:m+mb]
        ps = [prompt(e) for e in part]; fs = [p + e["text"] + END for p, e in zip(ps, part)]
        enc = tok(fs, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        lab = enc["input_ids"].clone(); lab[enc["attention_mask"] == 0] = -100
        for i, p in enumerate(ps): lab[i, :len(tok(p, add_special_tokens=False)["input_ids"])] = -100
        loss = model(**enc, labels=lab).loss * len(part) / len(batch)
        loss.backward(); tot += loss.item(); del enc, lab, loss
    if step == 0: log("peak mem", [f"{torch.cuda.max_memory_allocated(i)/2**30:.1f}G" for i in range(ng)])
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1; losses.append(tot)
    if step % 10 == 0: log(f"step {step} ex {step*CFG['bs']} loss {sum(losses[-10:])/10:.3f} ({el/step:.1f}s/step)")
    if not ckpt_done and el > budget / 2:  # mid-run checkpoint so a killed session still leaves something
        ckpt_done = True; tok.padding_side = "left"
        model.save_pretrained(f"{OUT}/adapter_mid"); results["mid"] = evaluate("mid", test[:CFG["n_mid"]])
        json.dump(results, open(f"{OUT}/results.json", "w"), indent=1); tok.padding_side = "right"
tok.padding_side = "left"
model.save_pretrained(f"{OUT}/adapter")
json.dump({"steps": step, "examples": step*CFG["bs"], "losses": losses}, open(f"{OUT}/train_log.json", "w"))
results["tuned"] = evaluate("tuned", test)
json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
log("done")
