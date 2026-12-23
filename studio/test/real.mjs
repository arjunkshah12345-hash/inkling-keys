// Calibrate on the studio's saved real calibration takes and report leave-one-out decoding quality.
// Usage: node studio/test/real.mjs
import fs from "node:fs";
import { calibrate, decode, cer } from "../decoder.js";
const dir = new URL("../takes/", import.meta.url);
const takes = fs.readdirSync(dir).filter(f => f.startsWith("cal-")).map(f => JSON.parse(fs.readFileSync(new URL(f, dir))))
  .filter(t => t.frames.length && t.frames.some(f => f.hands.length === 2));
console.log("usable real calibration takes:", takes.length);
const all = calibrate(takes.map(t => ({ frames: t.frames, keys: t.keys })));
console.log("fit on all:", JSON.stringify(all.diag), "lir", all.leftIsImageRight, "theta", all.theta);
for (let i = 0; i < takes.length; i++) {
  const rest = takes.filter((_, j) => j !== i), t = takes[i], gold = t.keys.map(k => k.ch).join("");
  const m = rest.length ? calibrate(rest.map(x => ({ frames: x.frames, keys: x.keys }))) : all;
  for (const [name, opt] of [["key timing", { keys: t.keys }], ["video only", {}]]) {
    const r = decode(t.frames, m, opt);
    console.log(`held-out ${i} ${name}: CER ${cer(r.g1, gold).toFixed(2)} presses ${r.presses.length}/${t.keys.length}\n   gold ${JSON.stringify(gold)}\n   pred ${JSON.stringify(r.g1)}`);
  }
}
