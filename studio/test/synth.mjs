// Synthetic check of studio/decoder.js: fake MediaPipe landmarks of a touch typist seen by a webcam that faces them.
// Usage: node studio/test/synth.mjs [path/to/test_sents.json]
import fs from "node:fs";
import { KEYS, calibrate, decode, defaultModel, cer } from "../decoder.js";

let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = (s = 1) => s * Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

const HOME = { L: { 1: "f", 2: "d", 3: "s", 4: "a" }, R: { 1: "j", 2: "k", 3: "l", 4: ";" } };
const HARD = process.env.HARD === "1";  // noisier tracking, sympathetic finger motion, hand drift, faster typing
const F = KEYS.f, J = KEYS.j, PX = 42, LAG = 70, FPS = 30, JIT = HARD ? 3 : 0.6;
let drift = [0, 0];
function cam([x, y, z]) {  // camera above the screen facing the typist: user's left is image right, far keys lower
  return [640 - PX * (x - 4.75 + drift[0]) + gauss(JIT), 330 - PX * 0.55 * (y - 1 + drift[1]) - PX * 0.8 * z + gauss(JIT), PX * 0.4 * y];
}
function handPose(h, tips) {
  const kx = h === "L" ? F.x : J.x, side = h === "L" ? -1 : 1, lm = Array.from({ length: 21 }, () => [0, 0, 0]);
  lm[0] = [kx + side * 1.2, 4.0, 0.4];
  for (let d = 1; d < 5; d++) lm[[5, 9, 13, 17][d - 1]] = [kx + side * (d - 1) * 0.9, 1.3, 0.8];
  lm[2] = [kx - side * 0.9, 2.3, 0.6];
  for (let d = 0; d < 5; d++) lm[[4, 8, 12, 16, 20][d]] = tips[d];
  for (let i = 0; i < 21; i++) if (!lm[i][0] && !lm[i][1]) lm[i] = lm[0];
  return lm.map(cam);
}
function typeSentence(text, t0) {
  // Returns frames + key events. Each press: the assigned finger moves to its key and dips over ~200 ms.
  const presses = []; let t = t0 + 400;
  const thumb = { L: [F.x + 0.6, 2.0, 0.3], R: [J.x - 0.6, 2.0, 0.3] };
  for (const ch of text) {
    let h, d, target;
    if (ch === " ") { h = "R"; d = 0; target = [J.x - 0.8 + gauss(0.3), 2.0 + gauss(0.1)]; }
    else { const k = KEYS[ch]; if (!k) continue; h = k.hand; d = k.digit; target = [k.x + gauss(0.2), k.y + gauss(0.2)]; }
    presses.push({ t, h, d, target, ch }); t += HARD ? 110 + 100 * rnd() : 140 + 120 * rnd();
  }
  const end = t + 500, frames = [], keys = presses.map(p => ({ t: p.t + 5, ch: p.ch }));
  for (let ft = t0; ft < end; ft += 1000 / FPS) {
    const pose = {}; if (HARD) drift = drift.map(v => 0.98 * v + gauss(0.02));
    for (const h of ["L", "R"]) {
      const tips = [thumb[h]];
      for (let d = 1; d < 5; d++) { const k = KEYS[HOME[h][d]]; tips.push([k.x, k.y, 0.35]); }
      for (const p of presses) if (p.h === h) {
        const a = Math.max(0, 1 - Math.abs(ft - p.t) / 110);  // 0..1 bump around the press
        if (a > 0 && HARD) for (const nd of [p.d - 1, p.d + 1]) if (nd >= 1 && nd <= 4) tips[nd] = [tips[nd][0], tips[nd][1], tips[nd][2] * (1 - 0.35 * a)];
        if (a > 0) { const r = tips[p.d]; tips[p.d] = [r[0] + (p.target[0] - r[0]) * Math.min(1, 2 * a), r[1] + (p.target[1] - r[1]) * Math.min(1, 2 * a), r[2] * (1 - a)]; }
      }
      pose[h] = handPose(h, tips);
    }
    frames.push({ t: ft + LAG, hands: [pose.L, pose.R] });
  }
  return { frames, keys, text };
}

const CAL = ["the quick brown fox jumps over the lazy dog.", "pack my box with five dozen liquor jugs.", "sphinx of black quartz, judge my vow."];
const testPath = process.argv[2] || new URL("../../data/test_sents.json", import.meta.url);
const TEST = JSON.parse(fs.readFileSync(testPath, "utf8")).slice(0, 12);
let clock = 0; const take = s => { const r = typeSentence(s, clock); clock += 20000; return r; };
const t1 = Date.now(), model = calibrate(CAL.map(take));
console.log("calibration", ((Date.now() - t1) / 1000).toFixed(1) + "s", JSON.stringify({ lir: model.leftIsImageRight, theta: model.theta, ...model.diag }));
for (const [name, m, timing] of [["uncalibrated, video", defaultModel(), false], ["calibrated, video", model, false], ["calibrated, key timing", model, true]]) {
  let e = 0, n = 0; const ex = [];
  for (const s of TEST) { const tk = take(s), r = decode(tk.frames, m, timing ? { keys: tk.keys } : {}); e += cer(r.g1, s) * s.length; n += s.length; ex.push([s, r.g1]); }
  console.log(`${name}: CER ${(e / n).toFixed(3)}`); ex.slice(0, 2).forEach(([g, p]) => console.log("   gold", JSON.stringify(g), "\n   pred", JSON.stringify(p)));
}
