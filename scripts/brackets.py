"""Turn the contextual classifier's top-3 per press into a compact hint string for Inkling:
confident presses are written as-is, unsure ones as [ab] (or [abc]); presses that are probably phantom are dropped.
Usage: python3 -I scripts/brackets.py data/   (reads *_h2.json, adds "hint" in place)
"""
import json, os, sys

P_SURE, P_ALT = 0.80, 0.08


def hint(top):
    out = []
    for alts in top:
        (c1, p1), rest = alts[0], alts[1:]
        if c1 == "" and p1 > 0.5: continue
        opts = [c for c, p in alts if c != "" and (c == c1 or (p1 < P_SURE and p >= P_ALT))]
        if not opts: continue
        out.append(opts[0] if len(opts) == 1 else "[" + "".join(opts) + "]")
    return "".join(out)


def main(d):
    for n in ("train_h2", "test_h2"):
        path = os.path.join(d, n + ".json"); exs = json.load(open(path))
        cov = tot = br = 0
        for e in exs:
            e["hint"] = hint(e["top"])
            for alts, l in zip(e["top"], e["lab"]):
                if not l: continue
                tot += 1; c1, p1 = alts[0]
                shown = [c for c, p in alts if c == c1 or (p1 < P_SURE and p >= P_ALT)]
                cov += l in shown; br += len(shown) > 1
        json.dump(exs, open(path, "w"))
        print(n, f"true char shown {cov/tot:.4f}  bracketed {br/tot:.3f}  e.g. {exs[0]['hint']!r}")


if __name__ == "__main__":
    main(sys.argv[1])
