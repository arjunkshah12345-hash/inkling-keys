"""Contextual per-press classifier: a small transformer reads every press in the sentence at once, so it
can calibrate to that typist's camera angle / habits and use letter context, then labels each press
(a character, or "" for a phantom press). Trained on freshly simulated sessions of the TRAIN sentences only.

Text: random word sequences drawn from the train books' vocabulary, not whole sentences, so the encoder can't
memorise sentences and lean on them (an earlier sentence-trained version scored 95% on seen sentences but
barely beat the histogram on the unseen test book). Validation uses held-out sentences.
Writes g1 (best char per press, phantoms dropped) and top-3 alternatives into data/train_h2.json / test_h2.json.
Usage: python3 -I scripts/enc.py data/ [minutes]
"""
import json, math, os, random, sys, time
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import simulate

FING = ["L0", "L1", "L2", "L3", "L4", "R0", "R1", "R2", "R3", "R4"]
CHARS = [""] + list(" ',.abcdefghijklmnopqrstuvwxyz;/")
CI = {c: i for i, c in enumerate(CHARS)}
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def feats(ev):
    out = []
    for e in ev:
        f, x, y, t = e.split()
        out.append((FING.index(f), (int(x) - 50) / 20, (int(y) - 50) / 20, int(t) / 5))
    return out


class Enc(nn.Module):
    def __init__(s, d=192, L=6):
        super().__init__()
        s.fe = nn.Embedding(len(FING), d); s.xy = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        s.fxy = nn.Linear(3 * len(FING), d)  # finger-specific position projection
        s.pos = nn.Embedding(128, d)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 6, 4 * d, 0.1, batch_first=True, norm_first=True), L)
        s.out = nn.Linear(d, len(CHARS))

    def forward(s, f, v, m):
        oh = torch.nn.functional.one_hot(f, len(FING)).float()
        fv = (oh.unsqueeze(-1) * v.unsqueeze(-2)).flatten(-2)
        h = s.fe(f) + s.xy(v) + s.fxy(fv) + s.pos(torch.arange(f.shape[1], device=f.device))
        return s.out(s.tr(h, src_key_padding_mask=~m))


def batchify(exs):
    n = max(len(e["ev"]) for e in exs)
    f = torch.zeros(len(exs), n, dtype=torch.long); v = torch.zeros(len(exs), n, 3); m = torch.zeros(len(exs), n, dtype=torch.bool)
    y = torch.full((len(exs), n), -100, dtype=torch.long)
    for i, e in enumerate(exs):
        for j, (fi, a, b, t) in enumerate(feats(e["ev"])):
            f[i, j] = fi; v[i, j] = torch.tensor([a, b, t]); m[i, j] = True
            if "lab" in e: y[i, j] = CI[e["lab"][j]]
    return f.to(dev), v.to(dev), m.to(dev), y.to(dev)


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]


@torch.no_grad()
def label(model, exs, bs=256):
    model.eval()
    for b in range(0, len(exs), bs):
        part = exs[b:b + bs]; f, v, m, _ = batchify(part)
        pr = model(f, v, m).softmax(-1).cpu()
        for i, e in enumerate(part):
            g1, alts = [], []
            for j in range(len(e["ev"])):
                p, ix = pr[i, j].topk(3)
                g1.append(CHARS[ix[0]]); alts.append([[CHARS[k], round(float(q), 3)] for q, k in zip(p, ix)])
            e["g1"] = "".join(g1); e["top"] = alts
    return exs


def main(d, minutes=25):
    torch.manual_seed(0); rng = random.Random(7)
    tr_s = json.load(open(os.path.join(d, "train_sents.json")))
    tr = json.load(open(os.path.join(d, "train.json"))); te = json.load(open(os.path.join(d, "test.json")))
    held = set(tr_s[-300:]); words = [w for s in tr_s[:-300] for w in s.split()]
    val = [e for e in tr if e["text"] in held][:512] or tr[-512:]  # sentences the encoder never trains on
    def text():  # 3-10 random words, like a sentence but never one it can memorise
        t = " ".join(rng.choice(words) for _ in range(rng.randint(3, 10)))
        return t[:60]
    model = Enc().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    lossf = nn.CrossEntropyLoss(ignore_index=-100)
    t0 = time.time(); step = 0; budget = minutes * 60
    while time.time() - t0 < budget:
        exs = []
        for _ in range(128):
            ev, lab = simulate(text(), rng); exs.append({"ev": ev, "lab": lab})
        exs = [e for e in exs if e["ev"]]
        frac = (time.time() - t0) / budget
        for g in opt.param_groups: g["lr"] = 4e-4 * min(1, (step + 1) / 300) * (0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        f, v, m, y = batchify(exs); model.train()
        loss = lossf(model(f, v, m).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if step % 500 == 0:
            with torch.no_grad():
                model.eval(); f, v, m, y = batchify(val); acc = ((model(f, v, m).argmax(-1) == y) & (y >= 0)).sum() / (y >= 0).sum()
            print(f"{(time.time()-t0)/60:5.1f}m step {step} loss {loss.item():.3f} val press-acc {acc:.4f}", flush=True)
    torch.save(model.state_dict(), os.path.join(d, "enc.pt"))
    label(model, te)
    cer = sum(lev(e["g1"], e["text"]) for e in te[:300]) / sum(len(e["text"]) for e in te[:300])
    print("NEW classifier test cer (first 300):", round(cer, 4))
    for e in te[:4]: print(" gold", e["text"], "\n g1  ", e["g1"])
    label(model, tr[6000:])
    json.dump(tr[6000:], open(os.path.join(d, "train_h2.json"), "w")); json.dump(te, open(os.path.join(d, "test_h2.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 25)
