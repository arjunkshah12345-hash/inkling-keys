"""Split public-domain Gutenberg books into short typeable sentences.
Train comes from several books, test from a different book (no overlap).
Usage: python3 -I scripts/sentences.py raw/ data/
"""
import json, os, re, sys

TRAIN = [1342, 84, 1661, 11, 2701, 345, 1260]
TEST = [98]
OK = re.compile(r"^[a-z ,.']+$")


def body(t):
    a = t.find("*** START OF"); b = t.find("*** END OF")
    t = t[t.index("\n", a) + 1 if a >= 0 else 0: b if b > 0 else None]
    return t.replace("\r", "")


def sents(path):
    t = body(open(path, encoding="utf-8", errors="ignore").read())
    t = re.sub(r"\s+", " ", t)
    t = t.replace("’", "'").replace("‘", "'").replace("_", "")
    out = []
    for s in re.split(r"(?<=[.!?])\s+", t):
        s = s.strip().lower().replace("!", ".").replace("?", ".")
        s = re.sub(r"[\"“”]", "", s).strip()
        if OK.match(s) and 15 <= len(s) <= 60 and " " in s and "mr." not in s and "mrs." not in s:
            out.append(re.sub(r" +", " ", s))
    return out


def main(raw, outd):
    def collect(ids):
        seen, out = set(), []
        for b in ids:
            for s in sents(os.path.join(raw, f"pg{b}.txt")):
                if s not in seen: seen.add(s); out.append(s)
        return out
    tr, te = collect(TRAIN), collect(TEST)
    te = [s for s in te if s not in set(tr)]
    json.dump(tr, open(os.path.join(outd, "train_sents.json"), "w"))
    json.dump(te, open(os.path.join(outd, "test_sents.json"), "w"))
    print(len(tr), "train sentences,", len(te), "test sentences; e.g.", tr[:3], te[:3])


if __name__ == "__main__":
    main(*sys.argv[1:3])
