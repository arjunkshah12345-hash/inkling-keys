# Inkling Keys Studio — Kaggle inference kernel (free T4 x2).
# Loads Inkling-2-Mini (4-bit) + the fine-tuned LoRA adapter and turns each recording's hand-only letter
# guesses into a sentence. studio/server.py fills JOBS_B64 (base64 JSON list of {"id", "g1"}) before pushing.
# Datasets: inkling-keys-data (cfg.json, nf4experts.py), inkling-keys-adapter (adapter_config.json, weights).
# Model loading mirrors kaggle/entry.py; keep the two in sync.
import base64, glob, json, os, subprocess, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
JOBS_B64 = "__JOBS_B64__"
JOBS = json.loads(base64.b64decode(JOBS_B64))
T0 = time.time()
def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)
src = os.path.dirname(glob.glob("/kaggle/input/**/cfg.json", recursive=True)[0])
ada = os.path.dirname(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)[0])
CFG = json.load(open(f"{src}/cfg.json"))
OUT = "/kaggle/working"
log("jobs", len(JOBS))
subprocess.run(f"{sys.executable} -m pip install -q transformers==5.25.1 peft==0.18.1 bitsandbytes accelerate", shell=True, check=True)
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import PeftModel
sys.path.insert(0, src)
MODEL = CFG.get("model", "unsloth/Inkling-2-Mini-unsloth-bnb-4bit")
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
GEN = "<|message_model|><|content_text|>"; END = "<|end_message|>"
INSTR = ("A camera watched someone's hands type a sentence; the keyboard was never visible. A per-press "
         "classifier turned each detected finger press into its best-guess character, so the string below has "
         "about one wrong character in five, plus missed and phantom presses.\n\nGuessed: ")
def prompt(g1):
    u = INSTR + g1 + "\n\nWhat sentence did they actually type? Reply with the sentence only, lowercase."
    return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, reasoning_effort="none") + GEN

ng = torch.cuda.device_count()
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkmod
from nf4experts import shrink_expert_init, install
shrink_expert_init(inkmod)
L = "model.language_model"
dm = {f"{L}.embed_tokens": 0, f"{L}.message_input": 0, f"{L}.final_input": 1 % ng, f"{L}.norm": 1 % ng,
      "lm_head": 1 % ng, "logit_softcap": 1 % ng, "model.vision_tower": 1 % ng}
for i in range(24): dm[f"{L}.layers.{i}"] = 0 if i < 12 else 1 % ng
model = AutoModelForImageTextToText.from_pretrained(MODEL, device_map=dm, dtype=torch.float16, ignore_mismatched_sizes=True)
install(model, MODEL, log)
for m in model.modules():
    if hasattr(m, "compute_dtype"):
        m.compute_dtype = torch.float16
        qs = getattr(getattr(m, "weight", None), "quant_state", None)
        if qs is not None: qs.dtype = torch.float16
for t in list(model.parameters()) + list(model.buffers()):
    if t.dtype == torch.bfloat16: t.data = t.data.to(torch.float16)
model = PeftModel.from_pretrained(model, ada); model.eval()
log("loaded model + adapter")
dev = model.get_input_embeddings().weight.device
answers = {}
with torch.no_grad():
    for j in JOBS:
        g1 = j["g1"].strip() or " "
        enc = tok([prompt(g1)], return_tensors="pt", add_special_tokens=False).to(dev)
        g = model.generate(**enc, max_new_tokens=min(96, len(g1) + 24), do_sample=False, pad_token_id=tok.pad_token_id,
                           eos_token_id=tok.convert_tokens_to_ids(END), no_repeat_ngram_size=4)
        out = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=False).split(END)[0].strip().lower()
        answers[j["id"]] = out; log(j["id"], repr(g1), "->", repr(out))
json.dump(answers, open(f"{OUT}/answers.json", "w"))
log("done")
