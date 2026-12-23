# Inkling Keys: reading typed text from hand motion alone

Site: https://arjunkshah12345-hash.github.io/inkling-keys/ · Author: Arjun Shah. Paper: [`paper/paper.pdf`](paper/paper.pdf) (source `paper/paper.md`).

A camera that sees only the hands, never the keyboard. A per-press classifier turns each detected finger press into a
guessed letter; a fine-tuned Inkling-2-Mini (4-bit MoE, LoRA) corrects the noisy string into the typed sentence.
Trained on free Kaggle 2×T4 GPUs. Data is simulated.

## Results (300 held-out sentences from an unseen book)

| System | CER | WER | Exact |
|---|---|---|---|
| Per-press classifier only | 0.194 | 0.612 | 0.3% |
| Inkling fine-tuned on raw hand coordinates | 0.772 | 1.031 | 0% |
| Classifier + fine-tuned Inkling corrector | 0.150 | 0.246 | 32.7% |
| Contextual press encoder (`scripts/enc.py`), no LM | 0.057 | 0.250 | 23.0% |
| **Encoder + character LM beam search (`scripts/lmdecode.py`), no GPU** | **0.036** | **0.154** | **39.0%** |

## Live studio: record yourself typing

```
python3 -I studio/server.py          # then open http://localhost:8790 in Chrome
```

1. **Calibrate.** Type 3 or more prompted sentences while the webcam sees both hands. Your key presses are used only here, because the text is known, to fit a keyboard layout to your hands and camera.
2. **Test.** Type anything and press Enter. The amber line is the hands-only letter guess, built live from the video. Your keystrokes are kept only to score it afterwards.
   *Video only* finds presses from finger motion. *Key timing assist* uses when each key went down, never which key.
3. **Ask Inkling.** Sends the letter guesses to the fine-tuned Inkling on Kaggle (`kaggle/infer.py`). The model is too big for a 16 GB Mac, so answers take minutes, longer if Kaggle queues the job. A slot must be free, because Kaggle allows 2 GPU sessions per account.

Takes (video landmarks, key events, guesses, answers) are saved in `studio/takes/`. One-time setup: `kaggle/launch.sh adapter` uploads the trained LoRA.
Check the decoder without a camera: `node studio/test/synth.mjs` (add `HARD=1` for noisier synthetic hands).

## Layout

- `scripts/sentences.py`: Gutenberg books → train/test sentences (test from a different book)
- `scripts/sim.py`: simulated hand-tracking press logs (camera, typist and detector noise)
- `scripts/baseline.py`: kNN per-press baseline
- `scripts/hint.py`: smoothed per-press classifier → noisy letter guesses (`data/*_h.json`)
- `scripts/enc.py`: contextual press encoder (transformer over the whole sentence's presses) → `data/*_h2.json`; `scripts/brackets.py` adds `[ab]` hints for unsure presses
- `scripts/lmdecode.py`: beam search over encoder guesses + character n-gram LM of the training books (CPU, under a minute)
- Next Inkling run (needs Kaggle GPU quota): `HINTS=train_h3 HINTS_TEST=test_h3 kaggle/launch.sh push`
- `kaggle/entry.py`, `kaggle/cfg.json`, `kaggle/nf4experts.py`: Kaggle training/eval kernel
- `kaggle/launch.sh`: `push` | `kernel` | `status` | `logs [n]` | `fetch`
- `scripts/watch_kaggle.sh`: poll the kernel until it starts or finishes
- `studio/`: live studio (`server.py`, `index.html`, `app.js`, `decoder.js`, `test/synth.mjs`), `kaggle/infer.py`: studio inference kernel
- `kaggle/out/out/`: results (`results.json`, `tuned.json` predictions, `adapter/` LoRA weights)

## Reproduce

```
python3 -I scripts/sentences.py raw/ data/
python3 -I scripts/sim.py data/
python3 -I scripts/baseline.py data/
python3 -I scripts/hint.py data/
kaggle/launch.sh push      # ~5.5 h on Kaggle T4 x2
kaggle/launch.sh fetch
```
