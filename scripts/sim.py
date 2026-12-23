"""Simulated hand-tracking keystroke events, with no keyboard visible.

What a camera pipeline (e.g. MediaPipe Hands + a press detector) would see per press:
which finger went down, where its fingertip was in the image, and the time since the last
press. The keyboard itself is never observed. Positions are re-expressed in a frame built
only from the hands: origin = midpoint of the two resting index knuckles, x-axis = left
knuckle -> right knuckle, unit = knuckle distance / 3 (index fingers rest on F and J, 3 keys apart).

Everything a real camera adds is randomized per session: camera rotation (incl. 180 deg when
filming from across the desk), foreshortening, perspective, typist accuracy, per-finger habits,
hand drift, which thumb hits space, finger mislabels, missed presses and phantom presses.

Usage: python3 -I scripts/sim.py data/  ->  data/train.json, data/test.json
"""
import json, math, os, random, sys

ROWS = [(-1.0, 0.0, "qwertyuiop"), (0.0, 0.25, "asdfghjkl;'"), (1.0, 0.75, "zxcvbnm,./")]
FINGER_OF_COL = ["L4", "L3", "L2", "L1", "L1", "R1", "R1", "R2", "R3", "R4", "R4"]
KEY = {}
for y, off, keys in ROWS:
    for c, ch in enumerate(keys):
        KEY[ch] = (c + off, y, FINGER_OF_COL[c])
F_KEY, J_KEY = KEY["f"], KEY["j"]
NEIGHBOR = {"L1": ["L2"], "L2": ["L1", "L3"], "L3": ["L2", "L4"], "L4": ["L3"],
            "R1": ["R2"], "R2": ["R1", "R3"], "R3": ["R2", "R4"], "R4": ["R3"], "L0": ["R0"], "R0": ["L0"]}
SCALE = 7  # quantization steps per key width


def session(rng):
    """Random typist + camera."""
    th = math.radians(rng.uniform(-15, 15)) + (math.pi if rng.random() < 0.5 else 0.0)
    return dict(
        sigma=rng.uniform(0.12, 0.32),
        habit={f: (rng.gauss(0, 0.12), rng.gauss(0, 0.12)) for f in NEIGHBOR},
        space_thumb=rng.choice(["R0", "R0", "R0", "L0", "alt"]),
        p_mislabel=rng.uniform(0, 0.06), p_miss=rng.uniform(0, 0.04), p_ghost=rng.uniform(0, 0.04),
        ikI=rng.uniform(0.13, 0.35),
        cam=dict(c=math.cos(th), s=math.sin(th), ys=rng.uniform(0.45, 1.0), persp=rng.uniform(-0.08, 0.08),
                 px=rng.uniform(25, 60), tx=rng.uniform(200, 440), ty=rng.uniform(150, 330)),
        knuckle=[(rng.gauss(0, 0.2), 1.3 + rng.gauss(0, 0.2)) for _ in range(2)],
    )


def to_image(p, cam):
    x, y = p
    x = x * (1 + cam["persp"] * y); y = y * cam["ys"]
    x, y = cam["c"] * x - cam["s"] * y, cam["s"] * x + cam["c"] * y
    return cam["tx"] + cam["px"] * x, cam["ty"] + cam["px"] * y


def hand_frame(lk, rk):
    """Frame from the two (median) index-knuckle image positions. Same code runs on real tracking."""
    ax, ay = rk[0] - lk[0], rk[1] - lk[1]
    d = math.hypot(ax, ay); ux, uy = ax / d, ay / d
    return ((lk[0] + rk[0]) / 2, (lk[1] + rk[1]) / 2), (ux, uy), d / 3.0


def encode(ev, frame):
    """ev: (finger, (img_x, img_y), dt_seconds) -> 'R1 62 40 3'."""
    (ox, oy), (ux, uy), unit = frame
    f, (x, y), dt = ev
    dx, dy = x - ox, y - oy
    u = (dx * ux + dy * uy) / unit; v = (-dx * uy + dy * ux) / unit
    q = lambda z: max(0, min(99, round(z * SCALE) + 50))
    return f"{f} {q(u)} {q(v)} {min(9, round(dt / 0.1))}"


def simulate(text, rng):
    S = session(rng); cam = S["cam"]
    mid = ((F_KEY[0] + J_KEY[0]) / 2, 0.0)
    lk = to_image((F_KEY[0] + S["knuckle"][0][0], S["knuckle"][0][1]), cam)
    rk = to_image((J_KEY[0] + S["knuckle"][1][0], S["knuckle"][1][1]), cam)
    events, labels = [], []
    drift = [0.0, 0.0]; prev_f = None; alt = 0
    for ch in text:
        drift = [d + rng.gauss(0, 0.03) for d in drift]
        if ch == " ":
            f = S["space_thumb"]
            if f == "alt": f = ("R0", "L0")[alt % 2]; alt += 1
            kx = mid[0] + (1.2 if f == "R0" else -1.2) + rng.gauss(0, 0.5); ky = 2.0 + rng.gauss(0, 0.15)
        else:
            kx, ky, f = KEY[ch]
            hx, hy = S["habit"][f]; kx += hx; ky += hy
        p = (kx + rng.gauss(0, S["sigma"]) + drift[0], ky + rng.gauss(0, S["sigma"]) + drift[1])
        dt = S["ikI"] * math.exp(rng.gauss(0, 0.35)) * (1.4 if f == prev_f else 1.0) * (1.5 if ch in " ,." else 1.0)
        prev_f = f
        if rng.random() < S["p_miss"]:
            continue
        seen_f = rng.choice(NEIGHBOR[f]) if rng.random() < S["p_mislabel"] else f
        events.append((seen_f, to_image(p, cam), dt)); labels.append(ch)
        if rng.random() < S["p_ghost"]:  # a finger twitch the detector counts as a press
            gf = rng.choice(list(NEIGHBOR)[:8])
            g = (p[0] + rng.gauss(0, 1.0), p[1] + rng.gauss(0, 0.8))
            events.append((gf, to_image(g, cam), rng.uniform(0.03, 0.15))); labels.append("")
    frame = hand_frame(lk, rk)
    return [encode(e, frame) for e in events], labels


def main(outd, n_train=24000, n_test=400):
    rng = random.Random(1234)
    tr_s = json.load(open(os.path.join(outd, "train_sents.json")))
    te_s = json.load(open(os.path.join(outd, "test_sents.json")))
    random.Random(0).shuffle(te_s)
    def make(sents, n):
        out = []
        for i in range(n):
            s = sents[i % len(sents)] if n <= len(sents) else rng.choice(sents)
            ev, lab = simulate(s, rng)
            out.append({"text": s, "ev": ev, "lab": lab})
        return out
    tr, te = make(tr_s, n_train), make(te_s, n_test)
    json.dump(tr, open(os.path.join(outd, "train.json"), "w"))
    json.dump(te, open(os.path.join(outd, "test.json"), "w"))
    print(len(tr), "train /", len(te), "test; example:", te[0]["text"], te[0]["ev"][:6])


if __name__ == "__main__":
    main(sys.argv[1])
