"""Local language correction, no GPU: beam search over the contextual encoder's top-3 guesses per press,
scored by encoder probability + a character n-gram language model of the training books (interpolated
Witten-Bell). A press may also be dropped (phantom), and one
letter may be inserted before a press (a press the camera missed), each with a penalty. The LM weight is tuned on training-book sentences only;
the test book is scored once at the end.
Usage: python3 -I scripts/lmdecode.py data/        (needs data/train_h2.json, test_h2.json from scripts/enc.py)
"""
import json, math, os, sys
from collections import defaultdict

N = 7  # n-gram order (characters)
BOS, EOS = "^", "$"


class CharLM:
    def __init__(self, sents, n=N):
        self.n = n; self.c = [defaultdict(lambda: defaultdict(int)) for _ in range(n)]
        for s in sents:
            t = BOS * (n - 1) + s + EOS
            for i in range(n - 1, len(t)):
                for k in range(n): self.c[k][t[i - k:i]][t[i]] += 1
        self.V = len({ch for s in sents for ch in s}) + 1
        self.tot = [{h: sum(d.values()) for h, d in ck.items()} for ck in self.c]
        self.cache = {}

    def p(self, hist, ch):
        key = (hist[-(self.n - 1):], ch)
        if key in self.cache: return self.cache[key]
        p = 1.0 / self.V
        for k in range(self.n):  # interpolate from unigram up to order n (Witten-Bell)
            h = hist[len(hist) - k:] if k else ""
            d = self.c[k].get(h)
            if not d: break
            tot, types = self.tot[k][h], len(d)
            lam = tot / (tot + types)
            p = lam * d.get(ch, 0) / tot + (1 - lam) * p
        self.cache[key] = p
        return p


CHARSET = " ',.abcdefghijklmnopqrstuvwxyz"


def decode(top, lm, w, beam=24, drop_pen=-3.0, ins_pen=None):
    beams = [(0.0, BOS * (N - 1))]
    for alts in top:
        if ins_pen is not None:  # optionally insert one missed letter before this press
            extra = []
            for sc, hist in beams:
                cands = sorted(CHARSET, key=lambda c: -lm.p(hist, c))[:4]
                extra += [(sc + ins_pen + w * math.log(lm.p(hist, c)), hist + c) for c in cands]
            pool = {}
            for sc, h in beams + extra:
                if h not in pool or pool[h] < sc: pool[h] = sc
            beams = sorted(((s, h) for h, s in pool.items()), reverse=True)[:beam]
        nxt = {}
        for sc, hist in beams:
            for ch, q in alts:
                if q < 0.02: continue
                if ch == "":  # phantom press: emit nothing
                    cand = (sc + math.log(q), hist)
                else:
                    cand = (sc + math.log(q) + w * math.log(lm.p(hist, ch)), hist + ch)
                if cand[1] not in nxt or nxt[cand[1]] < cand[0]: nxt[cand[1]] = cand[0]
            # allow dropping a press the encoder was sure about (e.g. a mis-detected phantom)
            if hist not in nxt or nxt[hist] < sc + drop_pen: nxt.setdefault(hist, sc + drop_pen)
        beams = sorted(((s, h) for h, s in nxt.items()), reverse=True)[:beam]
    best = max(beams, key=lambda b: b[0] + w * math.log(lm.p(b[1], EOS)))
    return best[1][N - 1:]


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]


def score(exs, preds):
    return {"cer": round(sum(lev(p, e["text"]) for p, e in zip(preds, exs)) / sum(len(e["text"]) for e in exs), 4),
            "wer": round(sum(lev(p.split(), e["text"].split()) for p, e in zip(preds, exs)) / sum(len(e["text"].split()) for e in exs), 3),
            "exact": round(sum(p == e["text"] for p, e in zip(preds, exs)) / len(exs), 3)}


def main(d):
    sents = json.load(open(os.path.join(d, "train_sents.json")))
    tune_set = set(sents[-300:])  # the encoder never trained on these sentences; the LM won't either
    lm = CharLM([s for s in sents if s not in tune_set])
    tr = json.load(open(os.path.join(d, "train_h2.json"))); te = json.load(open(os.path.join(d, "test_h2.json")))[:300]
    tune = [e for e in tr if e["text"] in tune_set][:300]
    print("tune", len(tune), "test", len(te))
    print("tune, encoder only", score(tune, [e["g1"] for e in tune]))
    best = None
    for w in (0.1, 0.15, 0.2, 0.3):
        for ins in (None, -5.0, -7.0):
            r = score(tune, [decode(e["top"], lm, w, ins_pen=ins) for e in tune]); print(f"tune w={w} ins={ins}", r)
            if not best or r["cer"] < best[2]["cer"]: best = (w, ins, r)
    w, ins = best[0], best[1]
    preds = [decode(e["top"], lm, w, ins_pen=ins) for e in te]
    print(f"TEST (unseen book), encoder only {score(te, [e['g1'] for e in te])}")
    print(f"TEST (unseen book), encoder + char LM w={w} ins={ins} {score(te, preds)}")
    for e, p in list(zip(te, preds))[:6]: print(" gold", e["text"], "\n enc ", e["g1"], "\n lm  ", p)
    json.dump({"w": w, "ins_pen": ins, "preds": preds, "metrics": score(te, preds)}, open(os.path.join(d, "lmdecode_test.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1])
