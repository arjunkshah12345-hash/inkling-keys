"""Generate the Inkling Keys walkthrough deck: index.html with every slide inline plus the slideshow island.
Edit SLIDES below and rerun: python3 -I scripts/build.py   (from studio/deck/)"""
import html, json, os

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUR = 5
E = html.escape

CSS = """
#root { position: absolute; inset: 0; background: #0d0e10; color: #e8e6e1; font-family: Inter, sans-serif; overflow: hidden; }
.pad { position: absolute; inset: 96px 128px 120px 128px; display: flex; flex-direction: column; }
.eyebrow { font: 600 30px/1 "JetBrains Mono", monospace; letter-spacing: .14em; text-transform: uppercase; color: #8b8f96; margin-bottom: 34px; }
h1 { font-size: 92px; line-height: 1.04; font-weight: 700; letter-spacing: -0.03em; margin: 0 0 30px; }
h2 { font-size: 72px; line-height: 1.08; font-weight: 700; letter-spacing: -0.025em; margin: 0 0 44px; }
p, li { font-size: 42px; line-height: 1.38; color: #c9c7c2; margin: 0; }
ul { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 26px; }
li { padding-left: 46px; position: relative; }
li::before { content: ""; position: absolute; left: 0; top: 24px; width: 18px; height: 3px; background: #5fd0c0; }
.mono { font-family: "JetBrains Mono", monospace; }
.amber { color: #f0b45a; } .teal { color: #5fd0c0; } .mute { color: #8b8f96; } .red { color: #e86a5f; }
.line { font: 500 50px/1.3 "JetBrains Mono", monospace; padding: 28px 36px; background: #15171a; border: 1px solid #262a30; border-radius: 16px; }
.tag { font: 600 28px/1 "JetBrains Mono", monospace; letter-spacing: .1em; text-transform: uppercase; color: #8b8f96; margin: 0 0 14px 4px; }
.row { display: flex; gap: 64px; align-items: stretch; }
.shot { border-radius: 18px; border: 1px solid #262a30; overflow: hidden; background: #000; display: flex; }
.shot img { display: block; width: 100%; height: 100%; object-fit: contain; }
.stat { flex: 1; background: #15171a; border: 1px solid #262a30; border-radius: 18px; padding: 44px 44px 40px; }
.stat .big { font: 700 104px/1 Inter, sans-serif; letter-spacing: -0.03em; margin-bottom: 22px; }
.stat .from { font: 500 44px/1 "JetBrains Mono", monospace; color: #8b8f96; margin-bottom: 18px; }
.stat p { font-size: 40px; }
.step { font: 700 30px/1 "JetBrains Mono", monospace; color: #0d0e10; background: #5fd0c0; border-radius: 99px; padding: 12px 22px; align-self: flex-start; margin-bottom: 30px; letter-spacing: .06em; }
.foot { position: absolute; left: 128px; bottom: 56px; font: 500 28px/1 "JetBrains Mono", monospace; color: #6e727a; letter-spacing: .06em; }
"""

def pipeline():
    steps = [("Hands", "webcam + MediaPipe", ""), ("Presses", "which finger moved", ""), ("Letters", "keyboard fitted to you", "amber"),
             ("Inkling", "fine-tuned on Kaggle", "teal"), ("Sentence", "what you meant", "")]
    boxes = []
    for i, (a, b, c) in enumerate(steps):
        boxes.append(f'<div data-anim style="flex:1;background:#15171a;border:1px solid #262a30;border-radius:18px;padding:36px 30px">'
                     f'<div class="{c}" style="font:700 50px/1.1 Inter, sans-serif;margin-bottom:16px">{a}</div><p style="font-size:40px">{b}</p></div>')
        if i < len(steps) - 1: boxes.append('<div data-anim style="align-self:center;font:500 56px/1 Inter, sans-serif;color:#5a5e66">→</div>')
    return '<div class="row" style="gap:22px;margin-top:26px">' + "".join(boxes) + "</div>"

SLIDES = [
 ("cover", "Cover", "Open on the claim. The camera only ever sees hands.",
  """<div class="pad" style="justify-content:center">
  <div class="eyebrow" data-anim>Inkling Keys · walkthrough</div>
  <h1 data-anim style="font-size:120px">Reading what you type<br>from your hands alone</h1>
  <p data-anim style="font-size:46px;margin-top:20px">A webcam, a keyboard model fitted to you, and a fine-tuned Inkling-2.</p>
  <p data-anim class="mute" style="font-size:40px;margin-top:70px">Arjun Shah · December 2026</p></div>"""),
 ("idea", "The idea", "Walk left to right. Only the last two steps involve a language model.",
  """<div class="pad"><div class="eyebrow" data-anim>The idea</div>
  <h2 data-anim>The camera never sees the keyboard</h2>""" + pipeline() + """
  <p data-anim style="margin-top:60px">Each press becomes a best-guess letter from where your fingertip was relative to your knuckles. Inkling turns the noisy letters into a sentence.</p></div>"""),
 ("first-try", "First try", "This is the negative result: 7 hours of training and it only learned to sound fluent.",
  """<div class="pad"><div class="eyebrow" data-anim>First try</div>
  <h2 data-anim>Inkling reading raw finger positions</h2>
  <div data-anim><div class="tag">You typed</div><div class="line">sustain yourself without that.</div></div>
  <div data-anim style="margin-top:34px"><div class="tag">Inkling, after 7 hours of training</div><div class="line red">i have been summoned to london.</div></div>
  <p data-anim style="margin-top:56px">77% of letters wrong. It learned to write fluent English, not to read coordinates.</p></div>"""),
 ("split", "Split the job", "The fix: let a tiny model do geometry, let Inkling do language.",
  """<div class="pad"><div class="eyebrow" data-anim>The fix</div>
  <h2 data-anim>Split the job</h2>
  <div data-anim><div class="tag">Hands only · per-press letter guesses</div><div class="line amber">sustain houtselit sithout that.</div></div>
  <div data-anim style="margin-top:34px"><div class="tag">Inkling · corrects the guesses</div><div class="line teal">sustain yourself without that.</div></div>
  <p data-anim style="margin-top:56px">A two-second classifier maps each press to a letter. Inkling does what language models are good at: fixing messy text.</p></div>"""),
 ("results", "Results", "All on 300 sentences from a book the model never saw. Simulated hands.",
  """<div class="pad"><div class="eyebrow" data-anim>Results · 300 sentences from an unseen book</div>
  <h2 data-anim>A third of sentences exactly right</h2>
  <div class="row" style="gap:36px">
   <div class="stat" data-anim><div class="from">61% →</div><div class="big teal">25%</div><p>of words wrong</p></div>
   <div class="stat" data-anim><div class="from">0.3% →</div><div class="big teal">33%</div><p>of sentences exactly right</p></div>
   <div class="stat" data-anim><div class="from">2× T4</div><div class="big">5 h</div><p>of training on free Kaggle GPUs</p></div>
  </div>
  <p data-anim class="mute" style="margin-top:48px">Before → after adding Inkling. Training data is simulated, not real webcam footage.</p></div>"""),
 ("start", "Walkthrough 1 · Start", "Real screenshot of the studio before the camera starts.",
  """<div class="pad"><div class="step" data-anim>WALKTHROUGH · 1 / 4</div>
  <div class="row" style="gap:64px;flex:1;min-height:0">
   <div style="flex:0 0 640px;display:flex;flex-direction:column">
    <h2 data-anim style="font-size:64px">Open the studio</h2>
    <div class="line" data-anim style="font-size:34px;margin-bottom:34px">python3 -I studio/server.py</div>
    <ul data-anim><li>Open <span class="mono teal">localhost:8790</span> in Chrome</li><li>Allow the camera</li><li>Both hands on the keyboard, in view</li></ul>
   </div>
   <div class="shot" data-anim style="flex:0 0 960px;align-self:center;aspect-ratio:1280/800"><img src="assets/studio-calibrate-full.png" alt="Inkling Keys Studio"></div>
  </div></div>"""),
 ("calibrate", "Walkthrough 2 · Calibrate", "Calibration is the only time key identity is used: the text is known.",
  """<div class="pad"><div class="step" data-anim>WALKTHROUGH · 2 / 4</div>
  <div class="row" style="flex:1;min-height:0">
   <div style="flex:1;display:flex;flex-direction:column">
    <h2 data-anim style="font-size:64px">Calibrate to your hands</h2>
    <ul data-anim><li>Type 3 or more of the prompted sentences, in lowercase, and press Enter after each</li><li>It fits a keyboard to your hands and camera</li><li>Watch <span class="teal">presses read as the right key</span></li></ul>
   </div>
   <div class="shot" data-anim style="flex:0 0 780px;align-self:center;aspect-ratio:534/366"><img src="assets/studio-calibrate-panel.png" alt="Calibrate panel"></div>
  </div></div>"""),
 ("test", "Walkthrough 3 · Test", "Video only is the honest test. Key timing assist isolates the position part.",
  """<div class="pad"><div class="step" data-anim>WALKTHROUGH · 3 / 4</div>
  <div class="row" style="flex:1;min-height:0">
   <div style="flex:1;display:flex;flex-direction:column">
    <h2 data-anim style="font-size:64px">Type anything</h2>
    <ul data-anim><li>Type a sentence and press Enter</li><li>The <span class="amber">amber line</span> builds live from the video</li><li><b>Video only</b> is the real test. <b>Key timing assist</b> knows when a key went down, never which key</li></ul>
   </div>
   <div class="shot" data-anim style="flex:0 0 780px;align-self:center;aspect-ratio:538/420"><img src="assets/studio-test-panel-full.png" alt="Test panel"></div>
  </div></div>"""),
 ("ask", "Walkthrough 4 · Ask Inkling", "Example is a real model output from the held-out test set, shown in the studio's take card layout.",
  """<div class="pad"><div class="step" data-anim>WALKTHROUGH · 4 / 4</div>
  <h2 data-anim style="font-size:64px">Ask Inkling</h2>
  <p data-anim style="margin-bottom:40px">Sends your takes' letter guesses to the fine-tuned model on Kaggle. Answers come back in minutes, scored against what you typed.</p>
  <div data-anim style="background:#15171a;border:1px solid #262a30;border-radius:18px;padding:34px 40px;display:grid;grid-template-columns:300px 1fr auto;row-gap:22px;column-gap:30px;align-items:baseline">
   <div class="tag" style="margin:0">you typed</div><div class="mono" style="font-size:44px">give me your arm, my love.</div><div></div>
   <div class="tag" style="margin:0">hands only</div><div class="mono amber" style="font-size:44px">tive me hohr arm, mh love.</div><div class="mono mute" style="font-size:36px">19% wrong</div>
   <div class="tag" style="margin:0">Inkling</div><div class="mono teal" style="font-size:44px">give me your arm, my love.</div><div class="mono mute" style="font-size:36px">0% wrong</div>
  </div>
  <p data-anim class="mute" style="margin-top:30px;font-size:34px">Example from the held-out test set (simulated hands).</p></div>"""),
 ("limits", "What to expect", "Set expectations before a live demo.",
  """<div class="pad"><div class="eyebrow" data-anim>Before you try it</div>
  <h2 data-anim>What to expect</h2>
  <ul data-anim>
   <li>Trained on simulated hands. Real webcams are messier, and the studio is how we find out by how much</li>
   <li>Spotting presses from video is the hardest part. Key timing assist shows how much it costs</li>
   <li>Inkling can make up a fluent sentence when the guesses are very noisy</li>
   <li>Kaggle allows two GPU sessions per account, and jobs can sit in a queue</li>
  </ul></div>"""),
 ("try", "Try it", "End on the two commands.",
  """<div class="pad" style="justify-content:center">
  <div class="eyebrow" data-anim>Try it</div>
  <h1 data-anim>Type something.<br><span class="teal">See if it gets it.</span></h1>
  <div class="line" data-anim style="font-size:40px;margin-top:40px;align-self:flex-start">python3 -I studio/server.py  →  localhost:8790</div>
  <p data-anim class="mute" style="margin-top:40px;font-size:40px">Paper: paper/paper.pdf · Arjun Shah</p></div>"""),
]

island = {"slides": [{"sceneId": sid, "notes": notes} for sid, _, notes, _ in SLIDES]}
# Every slide is a top-level scene inline in index.html (the slideshow contract); each registers its own timeline.
scoped = CSS.replace("#root", ".slide")
hosts = "\n".join(
    f'    <div id="{sid}" class="clip slide" data-composition-id="{sid}" data-start="{i * DUR}" data-duration="{DUR}" '
    f'data-label="{E(label)}" data-track-index="1" data-width="1920" data-height="1080">\n      '
    f'{body}\n      <div class="foot">INKLING KEYS · {i + 1:02d}</div>\n    </div>'
    for i, (sid, label, _, body) in enumerate(SLIDES))
# One root timeline drives every slide's entrance at that slide's start time.
timelines = "\n".join(
    f'      tl.fromTo("#{sid} [data-anim]", {{ opacity: 0, y: 24 }}, '
    f'{{ opacity: 1, y: 0, duration: 0.5, stagger: 0.08, ease: "power2.out" }}, {i * DUR + 0.1});'
    for i, (sid, *_) in enumerate(SLIDES))
open(f"{D}/index.html", "w").write(f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1920, height=1080" />
    <title>Inkling Keys · walkthrough</title>
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <!-- The player only auto-injects the runtime for decks with external scene files; an inline deck loads it itself so slides resolve. -->
    <script src="https://cdn.jsdelivr.net/npm/@hyperframes/core@0.10.44/dist/hyperframe.runtime.iife.js"></script>
    <style>
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: 1920px; height: 1080px; overflow: hidden; background: #0d0e10; }}
{scoped}
    </style>
  </head>
  <body>
    <script type="application/hyperframes-slideshow+json">
{json.dumps(island, indent=2)}
    </script>
    <div id="root" data-composition-id="root" data-start="0" data-duration="{len(SLIDES) * DUR}" data-width="1920" data-height="1080">
{hosts}
    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      const tl = gsap.timeline({{ paused: true }});
{timelines}
      tl.set({{}}, {{}}, {len(SLIDES) * DUR});
      window.__timelines["root"] = tl;
    </script>
  </body>
</html>
""")
print(len(SLIDES), "slides,", len(SLIDES) * DUR, "s")
