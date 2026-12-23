// Inkling Keys Studio decoder: webcam hand landmarks -> key presses -> letter guesses. Never reads key identity.
// Same hand-relative frame as scripts/sim.py (origin = midpoint of the index knuckles, x = left -> right knuckle,
// unit = knuckle distance / 3). Key events are used only (a) to calibrate, where the typed text is known,
// and (b) in the optional "timing assist" mode, which uses *when* a key went down, never *which* key.
//
// frame = {t: ms, hands: [lm, ...]}, lm = 21 MediaPipe landmarks [x, y, z] in pixels (z scaled like x).
// key   = {t: ms (same clock), ch: typed character}

const ROWS = [[-1.0, 0.0, "qwertyuiop"], [0.0, 0.25, "asdfghjkl;'"], [1.0, 0.75, "zxcvbnm,./"]];
const FINGER_OF_COL = ["L4", "L3", "L2", "L1", "L1", "R1", "R1", "R2", "R3", "R4", "R4"];
export const KEYS = {};  // ch -> {x, y, hand, digit}
for (const [y, off, keys] of ROWS)
  [...keys].forEach((ch, c) => { const f = FINGER_OF_COL[c]; KEYS[ch] = { x: c + off, y, hand: f[0], digit: +f[1] }; });
export const CHARSET = Object.keys(KEYS).concat([" "]);
const PRIOR = {" ": 0.16782, "'": 0.00311, ",": 0.01188, ".": 0.02952, a: 0.06376, b: 0.01182, c: 0.01726, d: 0.03415,
  e: 0.09975, f: 0.01412, g: 0.01379, h: 0.04953, i: 0.05589, j: 0.00147, k: 0.00719, l: 0.03435, m: 0.02229, n: 0.05017,
  o: 0.06033, p: 0.01168, q: 0.00103, r: 0.04406, s: 0.05152, t: 0.0687, u: 0.02414, v: 0.00786, w: 0.021, x: 0.00125,
  y: 0.01994, z: 0.00061, ";": 0.0003, "/": 0.0003};  // letter frequencies of the training books
const TIP = [4, 8, 12, 16, 20], MCP = [2, 5, 9, 13, 17];

export function defaultModel() {
  // Uncalibrated guess: textbook touch typing, camera facing the typist, presses = fingertip moving down in the image.
  const M = { L: [[1, 0], [0, 1], [-4.75, -1.3]], R: [[1, 0], [0, 1], [-4.75, -1.3]] };
  return { calibrated: false, leftIsImageRight: true, lag: 60, theta: 0.12,
    M, sigma: { L: 0.6, R: 0.6 }, keyMeans: {}, space: { mean: [0, 0.7], sd: 1.5 },
    conf: { same: 0.6, nb: 0.25, other: 0.1, handMiss: 0.05 }, spaceDigit: [0.7, 0.075, 0.075, 0.075, 0.075] };
}

// ---------- tracks ----------
const sub = (a, b) => a.map((v, i) => v - b[i]);
const norm = a => Math.hypot(...a);
const median = xs => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };

export function assignHands(frames, leftIsImageRight) {
  // Label each detected hand as the typist's L or R by which side of the image its index knuckle is on.
  let lastL = null, lastR = null;
  return frames.map(f => {
    const out = { t: f.t, L: null, R: null };
    if (f.hands.length >= 2) {
      const [a, b] = [...f.hands].sort((p, q) => p[5][0] - q[5][0]).slice(0, 2);
      [out.L, out.R] = leftIsImageRight ? [b, a] : [a, b];
    } else if (f.hands.length === 1 && (lastL || lastR)) {
      const h = f.hands[0], dl = lastL ? norm(sub(h[5], lastL[5])) : 1e9, dr = lastR ? norm(sub(h[5], lastR[5])) : 1e9;
      if (dl < dr) out.L = h; else out.R = h;
    }
    if (out.L) lastL = out.L; if (out.R) lastR = out.R;
    return out;
  });
}

function series(tr) {
  // rel[h][d][i] = fingertip minus its own knuckle, in hand-size units (null where the hand is missing).
  const rel = { L: [[], [], [], [], []], R: [[], [], [], [], []] };
  for (const f of tr) for (const h of ["L", "R"]) {
    const lm = f[h];
    for (let d = 0; d < 5; d++) {
      if (!lm) { rel[h][d].push(null); continue; }
      const s = Math.hypot(lm[9][0] - lm[0][0], lm[9][1] - lm[0][1]) || 1;
      rel[h][d].push(sub(lm[TIP[d]], lm[MCP[d]]).map(v => v / s));
    }
  }
  return rel;
}

function displacements(tr, rel) {
  // disp[h][d][i]: fingertip offset at frame i from that finger's rest pose (median over +-1.5 s; a finger spends
  // most of its time resting), so each press is one excursion and one peak. null if unknown.
  const disp = { L: [], R: [] };
  for (const h of ["L", "R"]) for (let d = 0; d < 5; d++) {
    const r = rel[h][d]; let lo = 0, hi = 0;
    disp[h][d] = tr.map((f, i) => {
      if (!r[i]) return null;
      while (tr[lo].t < f.t - 1500) lo++;
      while (hi < tr.length && tr[hi].t <= f.t + 1500) hi++;
      const win = []; for (let j = lo; j < hi; j += 2) if (r[j]) win.push(r[j]);
      if (win.length < 5) return null;
      return sub(r[i], [0, 1, 2].map(k => median(win.map(v => v[k]))));
    });
  }
  return disp;
}

export function prep(frames, leftIsImageRight) {
  const tr = assignHands(frames, leftIsImageRight);
  return { tr, disp: displacements(tr, series(tr)) };
}

function signals(disp) {
  // Press signal = how far the fingertip moved relative to its knuckle (any direction, so any camera angle works).
  const sig = { L: [], R: [] };
  for (const h of ["L", "R"]) for (let d = 0; d < 5; d++) sig[h][d] = disp[h][d].map(x => x ? norm(x) : -1);
  return sig;
}

function knuckleFrame(tr, i) {
  // Hand-relative axes from the index knuckles, medianed over +-600 ms to ride out press motion.
  const t = tr[i].t, Ls = [], Rs = [];
  for (let j = 0; j < tr.length; j++) if (Math.abs(tr[j].t - t) <= 600 && tr[j].L && tr[j].R) { Ls.push(tr[j].L[5]); Rs.push(tr[j].R[5]); }
  if (!Ls.length) return null;
  const lk = [0, 1].map(k => median(Ls.map(p => p[k]))), rk = [0, 1].map(k => median(Rs.map(p => p[k])));
  const ax = rk[0] - lk[0], ay = rk[1] - lk[1], dist = Math.hypot(ax, ay) || 1;
  return { o: [(lk[0] + rk[0]) / 2, (lk[1] + rk[1]) / 2], ux: ax / dist, uy: ay / dist, unit: dist / 3 };
}

function toPress(tr, h, d, i, prevT) {
  const lm = tr[i][h], fr = knuckleFrame(tr, i); if (!lm || !fr) return null;
  const dx = lm[TIP[d]][0] - fr.o[0], dy = lm[TIP[d]][1] - fr.o[1];
  const u = (dx * fr.ux + dy * fr.uy) / fr.unit, v = (-dx * fr.uy + dy * fr.ux) / fr.unit;
  return { t: tr[i].t, h, d, u, v, dt: prevT == null ? 0 : tr[i].t - prevT, i };
}

// ---------- press detection ----------
export function pressesFromVideo(tr, sig, theta) {
  // Peaks of the press signal above theta; near-simultaneous peaks on other fingers are sympathetic, keep the biggest.
  const peaks = [];
  for (const h of ["L", "R"]) for (let d = 0; d < 5; d++) {
    const s = sig[h][d]; let last = -1e9;
    for (let i = 1; i < s.length - 1; i++) {
      if (s[i] < theta || s[i] < s[i - 1] || s[i] < s[i + 1]) continue;
      let isMax = true;
      for (let j = i - 1; j >= 0 && tr[i].t - tr[j].t <= 60; j--) if (s[j] > s[i]) isMax = false;
      for (let j = i + 1; j < s.length && tr[j].t - tr[i].t <= 60; j++) if (s[j] > s[i]) isMax = false;
      if (isMax && tr[i].t - last > 100) { peaks.push({ h, d, i, s: s[i] }); last = tr[i].t; }
    }
  }
  peaks.sort((a, b) => a.i - b.i);
  const kept = [];
  for (const p of peaks) {
    const q = kept[kept.length - 1];
    if (q && tr[p.i].t - tr[q.i].t < 70) { if (p.s > q.s) kept[kept.length - 1] = p; } else kept.push(p);
  }
  const out = []; let prevT = null;
  for (const p of kept) { const x = toPress(tr, p.h, p.d, p.i, prevT); if (x) { out.push(x); prevT = x.t; } }
  return out;
}

export function pressesFromKeyTiming(tr, sig, keys, lag) {
  // For each key-down time, the finger moving most at that moment (+lag for camera latency), favouring motion
  // closest in time so the next keystroke's finger isn't picked when typing fast. Key identity is never used.
  const out = []; let prevT = null;
  for (const k of keys) {
    let best = null;
    for (let i = 0; i < tr.length; i++) {
      const dt = tr[i].t - (k.t + lag); if (dt < -80 || dt > 80) continue;
      const w = Math.exp(-((dt / 45) ** 2));
      for (const h of ["L", "R"]) for (let d = 0; d < 5; d++) {
        const s = sig[h][d][i] * w; if (s > -1 && (!best || s > best.s)) best = { h, d, i, s };
      }
    }
    const p = best && toPress(tr, best.h, best.d, best.i, prevT);
    if (p) { out.push(p); prevT = p.t; } else out.push(null);
  }
  return out;
}

// ---------- classification ----------
function keyMean(model, ch) {
  const k = KEYS[ch], M = model.M[k.hand], pred = [0, 1].map(j => k.x * M[0][j] + k.y * M[1][j] + M[2][j]);
  const km = model.keyMeans[ch]; if (!km) return pred;
  const n = km[2], tau = 3;  // shrink a key's observed mean toward the fitted layout
  return [0, 1].map(j => (n * km[j] + tau * pred[j]) / (n + tau));
}

export function classify(p, model) {
  const scores = [];
  for (const ch of CHARSET) {
    let lp = Math.log(PRIOR[ch] || 1e-4);
    if (ch === " ") {
      const [mu, sd] = [model.space.mean, model.space.sd];
      lp += Math.log(model.spaceDigit[p.d]) - ((p.u - mu[0]) ** 2 + (p.v - mu[1]) ** 2) / (2 * sd * sd) - 2 * Math.log(sd);
    } else {
      const k = KEYS[ch], c = model.conf, sg = model.sigma[k.hand], m = keyMean(model, ch);
      lp += Math.log(k.hand !== p.h ? c.handMiss : k.digit === p.d ? c.same : Math.abs(k.digit - p.d) === 1 ? c.nb : c.other);
      lp += Math.log(1 - model.spaceDigit[p.d] + 1e-3);
      lp += -((p.u - m[0]) ** 2 + (p.v - m[1]) ** 2) / (2 * sg * sg) - 2 * Math.log(sg);
    }
    scores.push([ch, lp]);
  }
  scores.sort((a, b) => b[1] - a[1]);
  const z = scores.reduce((s, x) => s + Math.exp(x[1] - scores[0][1]), 0);
  return scores.slice(0, 3).map(([ch, lp]) => ({ ch, p: Math.exp(lp - scores[0][1]) / z }));
}

export function decode(frames, model, { keys = null } = {}) {
  // keys given -> timing-assist mode (only their times are used); otherwise pure video.
  const { tr, disp } = prep(frames, model.leftIsImageRight), sig = signals(disp);
  const presses = (keys ? pressesFromKeyTiming(tr, sig, keys, model.lag) : pressesFromVideo(tr, sig, model.theta)).filter(Boolean);
  const guesses = presses.map(p => classify(p, model));
  return { presses, guesses, g1: guesses.map(g => g[0].ch).join("") };
}

// ---------- calibration ----------
function lstsq(X, Y) {
  // Solve min ||X B - Y|| for B (3x2) via normal equations.
  const XtX = [0, 1, 2].map(a => [0, 1, 2].map(b => X.reduce((s, r) => s + r[a] * r[b], 0) + (a === b ? 1e-6 : 0)));
  const XtY = [0, 1, 2].map(a => [0, 1].map(j => X.reduce((s, r, i) => s + r[a] * Y[i][j], 0)));
  const [[a, b, c], [d, e, f], [g, h, k]] = XtX, det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
  const inv = [[e * k - f * h, c * h - b * k, b * f - c * e], [f * g - d * k, a * k - c * g, c * d - a * f], [d * h - e * g, b * g - a * h, a * e - b * d]]
    .map(r => r.map(v => v / det));
  return [0, 1, 2].map(r => [0, 1].map(j => inv[r].reduce((s, v, m) => s + v * XtY[m][j], 0)));
}

function f1(det, keys, lag, tol = 100) {
  const used = new Set(); let tp = 0;
  for (const k of keys) {
    let bi = -1, bd = tol;
    det.forEach((p, i) => { const d = Math.abs(p.t - (k.t + lag)); if (d < bd && !used.has(i)) { bd = d; bi = i; } });
    if (bi >= 0) { used.add(bi); tp++; }
  }
  return tp ? 2 * tp / (det.length + keys.length) : 0;
}

export function calibrate(takes) {
  // takes: [{frames, keys: [{t, ch}]}] where the typed characters are known. Returns a fitted model + diagnostics.
  takes = takes.filter(tk => tk.frames.length > 10 && tk.keys.length > 3);
  if (!takes.length) throw new Error("no usable calibration takes");
  const base = defaultModel();
  // 1. camera latency: median offset from each key-down to the nearest fingertip-motion peak (direction-free).
  const prepped = [true, false].map(lir => takes.map(tk => ({ tk, ...prep(tk.frames, lir) })));
  const offs = [];
  for (const { tk, tr, disp } of prepped[0]) {
    const pk = pressesFromVideo(tr, signals(disp), 0.05);
    for (const k of tk.keys) {
      let bo = null;
      for (const p of pk) { const o = p.t - k.t; if (o > -100 && o < 300 && (bo === null || Math.abs(o - 60) < Math.abs(bo - 60))) bo = o; }
      if (bo !== null) offs.push(bo);
    }
  }
  const lag = offs.length >= 5 ? median(offs) : base.lag;
  // 2. for each camera orientation, fit the keyboard to the hands; keep the one where hands agree with keys more often.
  let best = null;
  for (const [oi, lir] of [true, false].entries()) {
    const P = prepped[oi], model = { ...base, calibrated: true, leftIsImageRight: lir, lag, keyMeans: {} };
    const obs = [];  // {h, d, u, v, ch}
    for (const { tk, tr, disp } of P) {
      const sig = signals(disp);
      pressesFromKeyTiming(tr, sig, tk.keys, lag).forEach((p, j) => { if (p) obs.push({ ...p, ch: tk.keys[j].ch }); });
    }
    const letters = obs.filter(o => KEYS[o.ch]);
    const match = letters.filter(o => KEYS[o.ch].hand === o.h);
    const handMatch = letters.length ? match.length / letters.length : 0;
    for (const h of ["L", "R"]) {
      const pts = match.filter(o => o.h === h);
      if (new Set(pts.map(o => o.ch)).size < 4) continue;
      const M = lstsq(pts.map(o => [KEYS[o.ch].x, KEYS[o.ch].y, 1]), pts.map(o => [o.u, o.v]));
      const res = pts.map(o => { const k = KEYS[o.ch]; return (o.u - (k.x * M[0][0] + k.y * M[1][0] + M[2][0])) ** 2 + (o.v - (k.x * M[0][1] + k.y * M[1][1] + M[2][1])) ** 2; });
      model.M[h] = M; model.sigma[h] = Math.max(0.15, Math.sqrt(res.reduce((a, b) => a + b, 0) / (2 * res.length)));
    }
    for (const ch of new Set(match.map(o => o.ch))) {
      const pts = match.filter(o => o.ch === ch);
      model.keyMeans[ch] = [pts.reduce((s, o) => s + o.u, 0) / pts.length, pts.reduce((s, o) => s + o.v, 0) / pts.length, pts.length];
    }
    const cnt = { same: 1, nb: 1, other: 1, handMiss: 1 };
    for (const o of letters) { const k = KEYS[o.ch]; cnt[k.hand !== o.h ? "handMiss" : k.digit === o.d ? "same" : Math.abs(k.digit - o.d) === 1 ? "nb" : "other"]++; }
    const tot = Object.values(cnt).reduce((a, b) => a + b, 0);
    model.conf = Object.fromEntries(Object.entries(cnt).map(([k, v]) => [k, v / tot]));
    const sp = obs.filter(o => o.ch === " ");
    if (sp.length >= 2) {
      model.space = { mean: [sp.reduce((s, o) => s + o.u, 0) / sp.length, sp.reduce((s, o) => s + o.v, 0) / sp.length], sd: 1.2 };
      const dc = [1, 1, 1, 1, 1]; sp.forEach(o => dc[o.d]++);
      const lc = [1, 1, 1, 1, 1]; letters.forEach(o => lc[o.d]++);
      const pS = sp.length / obs.length;  // P(space | detected digit) by Bayes on the calibration counts
      model.spaceDigit = dc.map((c, d) => { const a = pS * c / (sp.length + 5), b = (1 - pS) * lc[d] / (letters.length + 5); return Math.min(0.97, Math.max(0.01, a / (a + b))); });
    }
    // video-only threshold: best agreement between detected presses and key-downs
    let theta = base.theta, bestF = -1;
    for (const th of [0.03, 0.05, 0.07, 0.09, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4]) {
      const f = P.reduce((s, { tk, tr, disp }) => s + f1(pressesFromVideo(tr, signals(disp), th), tk.keys, lag), 0) / P.length;
      if (f > bestF) { bestF = f; theta = th; }
    }
    model.theta = theta;
    // calibration-set accuracy of the per-press classifier (optimistic: same data it was fit on)
    const acc1 = obs.length ? obs.filter(o => classify(o, model)[0].ch === o.ch).length / obs.length : 0;
    model.diag = { presses: obs.length, handMatch, pressF1: bestF, keyAccuracy: acc1, lag, sigma: model.sigma };
    if (!best || handMatch > best.diag.handMatch) best = model;
  }
  return best;
}

export function lev(a, b) {
  let p = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const c = [i];
    for (let j = 1; j <= b.length; j++) c.push(Math.min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (a[i - 1] !== b[j - 1])));
    p = c;
  }
  return p[b.length];
}
export const cer = (pred, gold) => gold.length ? lev(pred, gold) / gold.length : 0;
