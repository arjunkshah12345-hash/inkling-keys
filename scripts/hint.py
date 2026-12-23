"""Per-press letter classifier -> noisy letter guesses for the LLM to correct.
Smoothed histogram over (finger, x, y) cells, fitted on train[:FIT] only; applied to the rest of
train and to test, so training hints are as noisy as test hints. Adds "g1" (best letter per press)
and "g2" (runner-up) to each example in train.json / test.json.
Usage: python3 -I scripts/hint.py data/
"""
import json, os, sys
import numpy as np

FIT, R, SIG = 6000, 6, 1.6

def parse(e):
    f, x, y, _ = e.split(); return f, int(x), int(y)

def main(d):
    tr = json.load(open(os.path.join(d, "train.json"))); te = json.load(open(os.path.join(d, "test.json")))
    chars = sorted({c for ex in tr for c in ex["lab"]}); ci = {c: i for i, c in enumerate(chars)}
    pts = [(parse(e), l) for ex in tr[:FIT] for e, l in zip(ex["ev"], ex["lab"])]
    xs = [p[0][1] for p in pts]; ys = [p[0][2] for p in pts]
    x0, y0 = min(xs) - 20, min(ys) - 20; W, H = max(xs) - x0 + 21, max(ys) - y0 + 21
    fingers = sorted({p[0][0] for p in pts}); grid = {f: np.zeros((W, H, len(chars))) for f in fingers}
    for (f, x, y), l in pts: grid[f][x - x0, y - y0, ci[l]] += 1
    k = np.exp(-np.arange(-R, R + 1) ** 2 / (2 * SIG ** 2))
    prior = np.zeros(len(chars))
    for f in fingers:
        g = grid[f]
        for ax in (0, 1): g = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), ax, g)
        grid[f] = g + 1e-3 * g.sum((0, 1)) / g.sum()
    def guess(e):
        f, x, y = parse(e)
        if f not in grid: return " ", " "
        g = grid[f][min(max(x - x0, 0), W - 1), min(max(y - y0, 0), H - 1)]
        a = np.argsort(-g); return chars[a[0]], chars[a[1]]
    for ex in tr[FIT:] + te:
        g = [guess(e) for e in ex["ev"]]
        ex["g1"] = "".join(a for a, _ in g); ex["g2"] = "".join(b for _, b in g)
    def lev(a, b):
        p = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            c = [i]
            for j, cb in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
            p = c
        return p[-1]
    cer = sum(lev(e["g1"], e["text"]) for e in te) / sum(len(e["text"]) for e in te)
    print("hint cer on test", round(cer, 4))
    for e in te[:3]: print(" gold", e["text"], "\n g1  ", e["g1"], "\n g2  ", e["g2"])
    json.dump(tr[FIT:], open(os.path.join(d, "train_h.json"), "w")); json.dump(te, open(os.path.join(d, "test_h.json"), "w"))

if __name__ == "__main__":
    main(sys.argv[1])
