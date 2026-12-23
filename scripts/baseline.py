"""Non-LLM baseline: k-nearest-neighbour key classifier per (finger, x, y), no language model.
Trained on the simulator's true per-press labels (something the LLM never gets).
Usage: python3 -I scripts/baseline.py data/
"""
import json, os, sys
from collections import Counter


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]


def cer(pred, gold):
    return sum(lev(p, g) for p, g in zip(pred, gold)) / sum(len(g) for g in gold)


def parse(e):
    f, x, y, _ = e.split(); return f, int(x), int(y)


def main(d, k=15):
    tr = json.load(open(os.path.join(d, "train.json")))[:6000]
    te = json.load(open(os.path.join(d, "test.json")))
    bank = {}
    for ex in tr:
        for e, l in zip(ex["ev"], ex["lab"]):
            f, x, y = parse(e); bank.setdefault(f, []).append((x, y, l))
    preds = []
    for ex in te:
        out = []
        for e in ex["ev"]:
            f, x, y = parse(e)
            nn = sorted(bank[f], key=lambda r: (r[0] - x) ** 2 + (r[1] - y) ** 2)[:k]
            out.append(Counter(r[2] for r in nn).most_common(1)[0][0])
        preds.append("".join(out))
    gold = [ex["text"] for ex in te]
    res = {"cer": cer(preds, gold), "exact": sum(p == g for p, g in zip(preds, gold)) / len(gold), "n": len(gold)}
    print(json.dumps(res))
    for p, g in list(zip(preds, gold))[:5]: print(f"  gold: {g}\n  knn : {p}")
    json.dump({"metrics": res, "preds": preds}, open(os.path.join(d, "baseline_knn.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1])
