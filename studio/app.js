import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import { calibrate, decode, defaultModel, cer } from "./decoder.js";

const $ = id => document.getElementById(id);
const CAL_SENTENCES = [
  "the quick brown fox jumps over the lazy dog.",
  "pack my box with five dozen liquor jugs.",
  "sphinx of black quartz, judge my vow.",
  "how vexingly quick daft zebras jump.",
  "we promptly judged antique ivory buckles for the next prize.",
  "a wizard's job is to vex chumps quickly in fog.",
];
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const PREROLL = 1800, TAIL = 700;

let model = JSON.parse(localStorage.getItem("ik.model") || "null") || defaultModel();
let calTakes = [];  // frames are kept in memory only; the fitted model persists
let takes = JSON.parse(localStorage.getItem("ik.takes") || "[]");
let mode = localStorage.getItem("ik.mode") || "video";
let calIdx = +(localStorage.getItem("ik.calIdx") || 0);
let landmarker, video = $("video"), ctx = $("overlay").getContext("2d");
let ring = [], rec = null, lastDecode = null, fpsCount = 0;

// ---------- camera + tracking ----------
async function startCamera(deviceId) {
  if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
  const stream = await navigator.mediaDevices.getUserMedia({ video: { deviceId: deviceId ? { exact: deviceId } : undefined, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
  video.srcObject = stream; await video.play();
  $("pCam").textContent = `${video.videoWidth}×${video.videoHeight}`; $("pCam").className = "pill ok";
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
  const cur = stream.getVideoTracks()[0].getSettings().deviceId;
  $("camSel").innerHTML = devs.map(d => `<option value="${d.deviceId}" ${d.deviceId === cur ? "selected" : ""}>${d.label || "camera"}</option>`).join("");
}

function onFrame(now, meta) {
  if (landmarker && video.videoWidth) {
    const t = meta && meta.captureTime ? meta.captureTime : performance.now();
    const res = landmarker.detectForVideo(video, performance.now());
    const W = video.videoWidth, H = video.videoHeight;
    const hands = res.landmarks.map(lm => lm.map(p => [p.x * W, p.y * H, p.z * W]));
    const f = { t, hands };
    ring.push(f); while (ring.length && ring[0].t < t - PREROLL) ring.shift();
    if (rec) rec.frames.push(f);
    draw(hands); fpsCount++;
    const n = hands.length;
    $("pHands").textContent = `hands: ${n}/2`; $("pHands").className = "pill " + (n === 2 ? "ok" : n ? "warn" : "bad");
  }
  video.requestVideoFrameCallback(onFrame);
}

function draw(hands) {
  const c = $("overlay"), W = video.videoWidth, H = video.videoHeight;
  if (c.width !== W) { c.width = W; c.height = H; }
  ctx.clearRect(0, 0, W, H);
  const order = [...hands].sort((a, b) => a[5][0] - b[5][0]);
  order.forEach((lm, k) => {
    const isLeft = model.leftIsImageRight ? k === order.length - 1 && order.length === 2 : k === 0 && order.length === 2;
    ctx.strokeStyle = ctx.fillStyle = order.length < 2 ? "#bbbbbb" : isLeft ? "#7f9cf5" : "#46c2d2";
    ctx.lineWidth = 2; ctx.globalAlpha = .8;
    for (const [a, b] of BONES) { ctx.beginPath(); ctx.moveTo(lm[a][0], lm[a][1]); ctx.lineTo(lm[b][0], lm[b][1]); ctx.stroke(); }
    for (const i of [4, 8, 12, 16, 20]) { ctx.beginPath(); ctx.arc(lm[i][0], lm[i][1], 4, 0, 7); ctx.fill(); }
  });
  ctx.globalAlpha = 1;
  // flash fingertips of presses detected in the last 400 ms
  if (rec && lastDecode) {
    const tNow = rec.frames.length ? rec.frames[rec.frames.length - 1].t : 0;
    for (const p of lastDecode.presses) if (tNow - p.t < 400) {
      const f = rec.frames.find(fr => fr.t === p.t); if (!f) continue;
      const hs = [...f.hands].sort((a, b) => a[5][0] - b[5][0]); if (hs.length < 2) continue;
      const lm = (p.h === "L") === model.leftIsImageRight ? hs[1] : hs[0], tip = lm[[4, 8, 12, 16, 20][p.d]];
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 3; ctx.globalAlpha = 1 - (tNow - p.t) / 400;
      ctx.beginPath(); ctx.arc(tip[0], tip[1], 16, 0, 7); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
}

async function initTracking() {
  const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm");
  const opts = d => ({ baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", delegate: d },
    runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  try { landmarker = await HandLandmarker.createFromOptions(fs, opts("GPU")); }
  catch { landmarker = await HandLandmarker.createFromOptions(fs, opts("CPU")); }
}

// ---------- recording ----------
function startRec(kind) {
  rec = { kind, frames: [...ring], keys: [], t0: performance.now() };
  $("stage").classList.add("recording");
}

function onKey(e, kind) {
  if (e.key === "Enter") { e.preventDefault(); if (rec && rec.kind === kind) finishRec(); return; }
  if (e.key.length !== 1 || e.metaKey || e.ctrlKey) return;
  if (!rec) startRec(kind);
  rec.keys.push({ t: e.timeStamp, ch: e.key.toLowerCase() });
}

function finishRec() {
  const r = rec; $("stage").classList.remove("recording");
  setTimeout(() => {  // keep a little video after the last key so the last press has its rest pose
    rec = null;
    if (r.kind === "cal") finishCal(r); else finishTest(r);
  }, TAIL);
}

// ---------- calibration ----------
function renderCal() {
  const s = CAL_SENTENCES[calIdx % CAL_SENTENCES.length], typed = $("calInput").value;
  let i = 0; while (i < typed.length && typed[i] === s[i]) i++;
  $("calTarget").innerHTML = `<span class="done">${esc(s.slice(0, i))}</span><span class="cur">${esc(s.slice(i, i + 1) || " ")}</span>${esc(s.slice(i + 1))}`;
  $("calCount").textContent = calTakes.length ? `${calTakes.length} sentence${calTakes.length > 1 ? "s" : ""} this session` : "";
  const d = model.diag, pill = $("pCal");
  if (!model.calibrated || !d) { pill.textContent = "not calibrated"; pill.className = "pill warn"; $("calDiag").innerHTML = ""; return; }
  pill.textContent = `calibrated · ${Math.round(d.keyAccuracy * 100)}% keys`; pill.className = "pill " + (d.keyAccuracy > 0.5 ? "ok" : "warn");
  $("calDiag").innerHTML = [
    [d.presses, "presses fitted"], [pct(d.handMatch), "right hand found for the key"],
    [pct(d.keyAccuracy), "presses read as the right key (calibration data)"], [pct(d.pressF1), "presses found from video alone (F1)"],
    [Math.round(d.lag) + " ms", "camera delay"], [`${d.sigma.L.toFixed(2)} / ${d.sigma.R.toFixed(2)}`, "scatter L / R (keys)"],
  ].map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");
  // With touch typing the right hand should be found ~90%+ of the time; ~50% is a coin flip, which on real
  // recordings meant the camera couldn't see fingertips (front webcams see the backs of the hands).
  if (d.presses >= 30 && d.handMatch < 0.7)
    $("calDiag").insertAdjacentHTML("afterbegin", `<div class="warnbox">The camera can't tell which finger pressed: the right hand was found only ${pct(d.handMatch)} of the time, and a coin flip gets 50%. A webcam in front of you sees the backs of your hands, not your fingertips. Put the camera <b>above the keyboard looking down</b> (a phone on a stand works), keep both hands fully in view, then reset and calibrate again.</div>`);
}

function finishCal(r) {
  const target = CAL_SENTENCES[calIdx % CAL_SENTENCES.length];
  const seen = r.frames.filter(f => f.hands.length === 2).length / Math.max(1, r.frames.length);
  if (seen < 0.6) {  // don't fit on a take where the tracker mostly lost the hands
    $("calDiag").innerHTML = `<div class="warnbox">Both hands were tracked in only ${pct(seen)} of frames, so this take wasn't used. Make sure both hands are fully in view and well lit, then type the sentence again.</div>`;
    $("calInput").value = ""; return;
  }
  calTakes.push({ frames: r.frames, keys: r.keys });
  fetch("/api/takes", { method: "POST", body: JSON.stringify({ id: "cal-" + Date.now(), kind: "cal", target, typed: $("calInput").value, keys: r.keys, frames: r.frames }) }).catch(() => {});
  try { model = calibrate(calTakes); localStorage.setItem("ik.model", JSON.stringify(model)); }
  catch (err) { $("calDiag").innerHTML = `<div style="grid-column:1/-1">Couldn't calibrate: ${esc(err.message)}. Check that both hands are tracked while you type.</div>`; }
  calIdx++; localStorage.setItem("ik.calIdx", calIdx);
  $("calInput").value = ""; renderCal();
}

// ---------- test ----------
function finishTest(r) {
  const gold = $("testInput").value.trim().toLowerCase(); $("testInput").value = "";
  const out = decode(r.frames, model, mode === "timing" ? { keys: r.keys } : {});
  const take = { id: "t" + Date.now(), gold, g1: out.g1, mode, calibrated: !!model.calibrated, inkling: null, status: "" };
  takes.unshift(take); saveTakes(); renderTakes(); renderStream(out);
  fetch("/api/takes", { method: "POST", body: JSON.stringify({ ...take, kind: "test", keys: r.keys, frames: r.frames, presses: out.presses, model }) }).catch(() => {});
}

function liveTick() {
  if (rec && rec.kind === "test" && rec.frames.length > 20) {
    lastDecode = decode(rec.frames, model, mode === "timing" ? { keys: rec.keys } : {});
    renderStream(lastDecode);
  } else if (rec && rec.kind === "cal") { lastDecode = null; $("liveStream").textContent = ""; }
}

function renderStream(out) {
  $("liveStream").innerHTML = out.guesses.map(g => `<span class="c" style="opacity:${(0.35 + 0.65 * g[0].p).toFixed(2)}">${esc(g[0].ch)}</span>`).join("");
}

function renderTakes() {
  const el = $("takes");
  if (!takes.length) { el.innerHTML = '<div class="muted">No takes yet.</div>'; $("askBtn").disabled = true; return; }
  el.innerHTML = takes.map(t => {
    const ink = t.inkling != null ? `<span class="v i">${esc(t.inkling)}</span><span class="s">${pct(cer(t.inkling, t.gold))} wrong</span>`
      : `<span class="v muted">${esc(t.status || "not asked yet")}</span><span></span>`;
    return `<div class="take"><div class="top"><span>${t.mode === "timing" ? "key timing assist" : "video only"}${t.calibrated ? "" : " · uncalibrated"}</span><span>${new Date(+t.id.slice(1)).toLocaleTimeString()}</span></div>
      <div class="row"><span class="k">you typed</span><span class="v">${esc(t.gold)}</span><span></span></div>
      <div class="row"><span class="k">hands only</span><span class="v h">${esc(t.g1)}</span><span class="s">${pct(cer(t.g1, t.gold))} wrong</span></div>
      <div class="row"><span class="k">Inkling</span>${ink}</div></div>`;
  }).join("");
  const pending = takes.filter(t => t.inkling == null && !t.status.startsWith("sent"));
  $("askBtn").disabled = !pending.length; $("askBtn").textContent = pending.length ? `Ask Inkling (${pending.length})` : "Ask Inkling";
  $("takesNote").textContent = "error = letters wrong vs what you typed";
}

// ---------- Inkling on Kaggle ----------
async function askInkling() {
  const items = takes.filter(t => t.inkling == null && !t.status.startsWith("sent")).map(t => ({ id: t.id, g1: t.g1 }));
  $("askBtn").disabled = true;
  const r = await fetch("/api/inkling", { method: "POST", body: JSON.stringify({ items }) }).then(r => r.json()).catch(e => ({ error: String(e) }));
  if (r.error) { $("inkMsg").textContent = r.error; $("askBtn").disabled = false; return; }
  for (const t of takes) if (items.some(i => i.id === t.id)) t.status = "sent to Kaggle…";
  saveTakes(); renderTakes(); pollInkling();
}

async function pollInkling() {
  const j = await fetch("/api/inkling").then(r => r.json()).catch(() => null);
  if (!j) return;
  const label = { idle: "Inkling idle", pushed: "Inkling: sent", QUEUED: "Inkling: waiting for a Kaggle GPU", RUNNING: "Inkling: running on Kaggle", COMPLETE: "Inkling: done", ERROR: "Inkling: error" }[j.state] || j.state;
  $("pInk").textContent = label; $("pInk").className = "pill " + (j.state === "ERROR" ? "bad" : j.state === "COMPLETE" || j.state === "idle" ? "ok" : "warn");
  const ids = new Set(j.items.map(i => i.id));
  for (const t of takes) if (ids.has(t.id) && t.inkling == null) {
    if (j.answers[t.id] != null) { t.inkling = j.answers[t.id]; t.status = ""; }
    else if (j.state === "ERROR") t.status = "failed (see below)";
    else if (j.state !== "idle") t.status = j.state === "RUNNING" ? "running on Kaggle (loading takes ~3 min)…" : "waiting for a free Kaggle GPU…";
  }
  saveTakes(); renderTakes();
  $("inkMsg").textContent = j.state === "ERROR" ? j.message : j.log || "";
  if (["pushed", "QUEUED", "RUNNING"].includes(j.state)) setTimeout(pollInkling, 10000);
}

// ---------- misc ----------
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = x => Math.round(x * 100) + "%";
const saveTakes = () => localStorage.setItem("ik.takes", JSON.stringify(takes.slice(0, 100)));
function setMode(m) {
  mode = m; localStorage.setItem("ik.mode", m);
  document.querySelectorAll("#modeSeg button").forEach(b => b.classList.toggle("on", b.dataset.mode === m));
  $("modeNote").textContent = m === "video"
    ? "Presses are found from finger motion alone. This is the real test, and the hardest part."
    : "Uses when each key went down (never which key) to find presses, then reads the letter from your hand. It isolates how well positions work.";
}

document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === b));
  document.querySelectorAll(".step").forEach(s => s.classList.toggle("on", s.id === "tab-" + b.dataset.tab));
  $("liveLabel").textContent = b.dataset.tab === "cal" ? "Hands-only guess, live (test mode)" : "Hands-only guess, live";
});
document.querySelectorAll("#modeSeg button").forEach(b => b.onclick = () => setMode(b.dataset.mode));
$("calInput").addEventListener("keydown", e => onKey(e, "cal"));
$("calInput").addEventListener("input", renderCal);
$("testInput").addEventListener("keydown", e => onKey(e, "test"));
$("calSkip").onclick = () => { if (!rec) { calIdx++; localStorage.setItem("ik.calIdx", calIdx); $("calInput").value = ""; renderCal(); } };
$("calReset").onclick = () => { calTakes = []; model = defaultModel(); localStorage.removeItem("ik.model"); renderCal(); };
$("camSel").onchange = e => startCamera(e.target.value);
$("askBtn").onclick = askInkling;
setInterval(liveTick, 300);
setInterval(() => { $("fps").textContent = fpsCount ? `${fpsCount} fps tracking` : ""; fpsCount = 0; }, 1000);

setMode(mode); renderCal(); renderTakes(); pollInkling();
if (model.calibrated) $("calCount").textContent = "using saved calibration. Add sentences to refine it (refits from this session's takes only).";
(async () => {
  try {
    await startCamera();
    $("stageHint").textContent = "Loading hand tracker…";
    await initTracking();
    $("stageHint").style.display = "none";
    video.requestVideoFrameCallback(onFrame);
  } catch (err) {
    $("stageHint").textContent = "Camera or hand tracker failed: " + err.message;
    $("pCam").textContent = "camera error"; $("pCam").className = "pill bad";
  }
})();
