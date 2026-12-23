---
title: "Reading Typed Text From Hand Motion Alone: A Small Language Model as a Keyboard-Free Decoder"
author: "Arjun Shah"
date: "December 2026"
---

# Abstract

We ask whether a sentence can be recovered from a typist's hand motion alone, without the camera ever seeing the keyboard. We build a simulator for what a hand-tracking pipeline would output for each key press: which finger pressed, where its fingertip was relative to the hands, and the time since the last press. The simulator randomizes the camera, the typist and the press detector. Then we fine-tune Inkling-2-Mini, a 4-bit mixture-of-experts language model, on two free Kaggle T4 GPUs. Fine-tuning on the raw press log fails: after 7 hours the model reaches 0.77 character error rate (CER), well behind a simple per-press nearest-neighbour classifier (0.20). The model learns fluent English but not the geometry of the keyboard. Splitting the job works better. A cheap classifier maps each press to a guessed character, and the language model rewrites that noisy string into a sentence. On sentences from a book never seen in training, this two-stage decoder cuts word error rate from 0.61 to 0.25 and gets 32.7% of sentences exactly right, against 0.3% for the classifier alone. Training took 5 hours on free GPUs and used 3,864 example sentences. All code, data generation and training scripts run on free hardware.

# 1. Introduction

Typing leaks information. Earlier work recovered keystrokes from sound, from wrist-worn motion sensors, and from video of the keyboard. We study a harder and more private-feeling setting: a camera that sees only the hands, for example a video call or a laptop webcam pointed at someone across a desk. The keyboard, its position and its layout are never observed.

The task splits naturally in two:

1. **Geometry.** Map each finger press to a likely key, using finger identity and fingertip position relative to the hands.
2. **Language.** Turn a noisy character sequence, with substitutions, missed presses and phantom presses, into the sentence the person most likely meant.

Large language models are strong at the second part. Our question is whether a small model, fine-tuned cheaply, can also learn the first part from text-serialized coordinates, and if it can't, what the right split of labour is.

**Contributions.**

- A keyboard-free keystroke simulator that randomizes camera pose (including filming from across the desk), foreshortening, perspective, typist accuracy, per-finger habits, hand drift, thumb choice for space, finger mislabels, missed presses and phantom presses.
- A recipe for fine-tuning Inkling-2-Mini (4-bit MoE) on free 2×T4 hardware. Transformers cannot load its packed expert weights, so we keep them packed and unpack per expert on demand.
- A negative result: end-to-end fine-tuning on raw press logs learns a language prior, not keyboard geometry.
- A two-stage decoder (per-press classifier plus language-model correction) and its evaluation on held-out text from an unseen book.

# 2. Setting and Data

## 2.1 What the camera sees

For each detected press, a hand tracker (e.g. MediaPipe Hands plus a press detector) gives:

- **finger**: hand (L/R) and digit (0 thumb … 4 pinky);
- **fingertip position** in image pixels;
- **inter-press interval**.

We re-express positions in a frame built only from the hands. The origin is the midpoint of the two resting index knuckles, the x-axis runs left knuckle $\to$ right knuckle, and the unit is one third of the knuckle distance, since index fingers rest on F and J, three keys apart. This makes the representation invariant to camera rotation, distance and in-plane translation. Each press is serialized as a short token such as `R1 62 40 3` (finger, x, y quantized to 1/7 key, interval in tenths of a second).

## 2.2 Simulator

Each sentence is typed by a freshly sampled session (Table 1). Keys follow a standard QWERTY touch-typing finger assignment.

| Factor | Distribution |
|---|---|
| Camera rotation | U(−15°, 15°), plus 180° with p = 0.5 |
| Vertical foreshortening | U(0.45, 1.0) |
| Perspective skew | U(−0.08, 0.08) |
| Typist scatter σ (keys) | U(0.12, 0.32) |
| Per-finger habit offset | N(0, 0.12) per axis |
| Hand drift | Random walk, σ = 0.03 per press |
| Space thumb | Right (60%), left (20%), alternating (20%) |
| Finger mislabel rate | U(0, 6%) |
| Missed press rate | U(0, 4%) |
| Phantom press rate | U(0, 4%) |
| Mean inter-key interval | U(0.13, 0.35) s, log-normal jitter |

*Table 1. Per-session randomization.*

## 2.3 Text

Sentences come from public-domain Project Gutenberg books, lowercased and restricted to letters, space, comma, period and apostrophe, 15–60 characters. **Training** uses seven books (*Pride and Prejudice*, *Frankenstein*, *Sherlock Holmes*, *Alice in Wonderland*, *Moby-Dick*, *Dracula*, *Jane Eyre*); **test** uses a different book, *A Tale of Two Cities*. There is zero sentence overlap. We generate 24,000 training and 400 test examples (mean test sentence length 35.8 characters).

# 3. Methods

## 3.1 Model

Inkling-2-Mini, Unsloth 4-bit (NF4) release, split across two 16 GB T4s (layers 0–11 on GPU 0, 12–23 on GPU 1). T4s lack native bf16, so all compute runs in fp16. Transformers 5.25 discards the packed NF4 expert tensors and tries to allocate full-size fp16 experts, which do not fit. We patch expert initialization to allocate placeholders, load the packed weights directly, and dequantize one expert at a time in both forward and backward passes (self-tested against reference outputs at load).

Fine-tuning uses LoRA (r = 32, α = 64, dropout 0.05) on the attention projections of all 24 layers, AdamW at lr 2·10⁻⁴ with 30-step warm-up, gradient clipping at 1.0, gradient checkpointing, and loss on the answer tokens only. Decoding is greedy.

## 3.2 Variant A: end-to-end on raw press logs

The prompt explains the log format and lists every press, one per line; the target is the sentence. Batch 4 (2 × 2 accumulation), 570 steps (2,280 examples) in a 7-hour budget.

## 3.3 Variant B: classifier + language-model correction

1. **Per-press classifier.** For each finger, a Gaussian-smoothed 2D histogram over quantized (x, y) of the true character, fitted on the first 6,000 training sentences only. Each press is mapped to its most likely character.
2. **Correction.** The language model sees only the guessed string (e.g. `the president rang his belo,. and sirhb sarmth reshmed.`) and is trained on the remaining 18,000 sentences to output the true sentence. Batch 8 (4 × 2 accumulation), 483 steps (3,864 examples) in a 5-hour budget, 36 s per step. The classifier never saw these sentences, so the training hints are exactly as noisy as the test hints.

## 3.4 Baselines and metrics

- **kNN** (k = 15) per finger on (x, y), no language model.
- **Classifier only** (stage 1 of Variant B).
- **Inkling, untrained**, on each prompt format.

Metrics: character error rate (Levenshtein distance / reference length), word error rate, and exact-sentence match.

# 4. Results

| System | CER $\downarrow$ | WER $\downarrow$ | Exact $\uparrow$ | Test n |
|:----------------------------|----:|----:|----:|---:|
| kNN per press | 0.196 | 0.610 | 1.0% | 300 |
| Per-press classifier | 0.194 | 0.612 | 0.3% | 300 |
| Inkling, untrained, raw log | 0.963 | 1.281 | 0% | 24 |
| Inkling, tuned, raw log (A) | 0.772 | 1.031 | 0% | 300 |
| Inkling, untrained, corrector | 0.392 | 0.600 | 4.2% | 48 |
| Inkling, tuned, corrector (B) | 0.150 | 0.246 | 32.7% | 300 |
| Contextual press encoder (C), no LM | 0.057 | 0.250 | 23.0% | 300 |
| Encoder + character LM beam search (D), no GPU | **0.036** | **0.154** | **39.0%** | 300 |

*Table 2. Held-out results on sentences from an unseen book (*A Tale of Two Cities*). The first two rows and the last row use no language model. Rows with n = 300 use the same 300 test sentences. Untrained rows use a smaller subset because generation on T4s is slow.*

**Variant A learns language, not geometry.** Training loss falls from 4.7 to about 3.0 within 150 steps and then plateaus for the remaining 420 steps. Outputs become fluent but unrelated to the input: for *"sustain yourself without that."* the model writes *"i have been summoned to london."* The model has learned which sentences are likely, but not how to read coordinates. With roughly 2,300 examples seen (44 s per step on T4s, dominated by long prompts and per-expert dequantization), it never connects the numbers to keys.

**Variant B: the language model as a corrector.** Out of the box, Inkling makes the classifier's guesses *worse*: 0.39 CER against 0.19, because it rewrites freely. After fine-tuning, training loss falls to about 0.5–0.6. On the 300 held-out sentences the model:

- cuts **word error rate by 60%** (0.612 $\to$ 0.246) and character error rate by 23% (0.194 $\to$ 0.150);
- recovers **32.7% of sentences exactly**, against 0.3% for the classifier and 1.0% for kNN;
- gets 41% of sentences to within two character edits;
- improves on the classifier's string for 202 of 300 sentences, ties on 23 and makes 75 worse.

Word error rate drops much more than character error rate because the classifier's mistakes are scattered. Almost every word has one wrong letter, so nearly every word is wrong, while the model mostly fixes whole words or gets them wholly wrong. The checkpoint halfway through training scored 0.139 CER and 21% exact on the first 100 test sentences. The final model scored 0.150 CER and 32.7% exact on all 300. These are different subsets, so we do not read them as a CER regression.

**Failure modes.** The 75 regressions fall into three groups. (i) *Fluent hallucination*: when the guessed string is very noisy, the model substitutes a plausible sentence, e.g. *"i have been a bastille prisoner."* $\to$ *"you have been a vastly good friend."* (ii) *Rare proper nouns from the test book* (Lorry, Cruncher, Tellson's) become common words (*lord's*, *humbug*, *telegram's*). (iii) One degenerate repetition loop (*"meek meek meek …"*), which a repetition penalty or length cap would remove.

Qualitative examples (gold / classifier / corrected):

| Typed (gold) | Classifier guess | Inkling, fine-tuned |
|---|---|---|
| sustain yourself without that. | sustain houtselit sithout that. | sustain yourself without that. (exact) |
| give me your arm, my love. | tive me hohr arm, mh love. | give me your arm, my love. (exact) |
| the president rang his bell, and with warmth resumed. | the president rang his belo,. and sirhb sarmth reshmed. | the president rang his bell. and sir henry harked reshmed. |
| you must know tellson's bank in london. | you mywt ihw teolsaon''s bani in ooomeon. | you must have telegram's bank in london. |
| lorry's hearth like a man who had done with it. | lorth's heattn like a man sio hd done stn it. | lord's heathen like a man who had done wrong. |
| i have been a bastille prisoner. | u have been a vastiooe risoer. | you have been a vastly good friend. (hallucinated) |

*Table 3. Rows 1, 3 and 4 are the first three test sentences. Rows 2, 5 and 6 illustrate the success and failure patterns.*

**Variant C: a contextual press encoder.** The per-press classifier in Variant B looks at one press at a time. A small transformer (6 layers, width 192, trained for 20 minutes on a laptop GPU) instead reads every press of the sentence together, so it can adapt to that session's camera, scatter and finger habits, and it labels phantom presses for removal. Our first version, trained on simulated typing of the training sentences, reached 95% per-press accuracy on those sentences but only 0.188 CER on the test book: it had memorised sentences. Training on random sequences of 3–10 words from the training vocabulary removes that shortcut. On held-out sentences it reaches 96% per-press accuracy, and on the unseen test book **0.057 CER**, a 71% reduction from the 0.194 of the per-press classifier, with 23% of sentences exactly right before any language model is applied. Its top-3 guesses contain the true character for 98.6% of presses. **Variant D: encoder + character language model, no GPU.** A beam search (width 24) combines the encoder's top-3 guesses per press with a 7-gram character language model of the training books (interpolated Witten–Bell). A press can be dropped as a phantom, and one letter can be inserted where the camera missed a press, each with a penalty. The LM weight (0.2) and insertion penalty were chosen on 300 held-out training-book sentences. On the unseen test book this gives **0.036 CER, 0.154 WER and 39.0% exact sentences**. That beats Variant B on all three metrics, with no GPU and under a minute of CPU time for 300 sentences. Remaining errors are mostly rare words and names the training books lack (*bastille* $\to$ *vastill*), which is where a large language model should help most. Fine-tuning Inkling to correct this encoder's output, with uncertain presses shown as bracketed alternatives such as `[ol]`, is the next step. It was not run because the free GPU quota was exhausted.

**Real webcams.** We also recorded real calibration takes in the live studio with a laptop webcam facing the typist. There, the hand that pressed was identified only 51% of the time, and fingertip motion showed no peak at key-down times. Tracked fingertips jittered by about 12% of hand size per frame at rest, as much as during typing. A front-facing camera sees the backs of the hands, so fingertip positions are inferred rather than observed. The method needs a camera that sees the fingers, for example one mounted above the keyboard. All results in Table 2 are on simulated hands.

# 5. Discussion

**Division of labour.** Mapping a fingertip position to a key is a low-dimensional, local problem. A histogram solves it in two seconds on a laptop. Asking a language model to learn it from text-encoded integers wastes its capacity and its training budget. The model's real advantage is the language prior, and Variant B puts that prior where it helps.

**Privacy implications.** Hands are visible in most video calls, streams and screen recordings, often while people type passwords or messages. If text is recoverable from hand motion alone, hiding the keyboard is not enough. Possible mitigations include blurring or cropping hands while typing, and on-device detection of typing in outgoing video.

**Limitations.**

- All data is simulated. Real hand trackers have different noise, occlusion and press-detection errors, and real typists don't follow textbook finger assignments.
- The stage-1 classifier is trained on per-press labels, which a real attacker would need to obtain by calibration (e.g. typing known text once, or self-supervision from language-model output).
- Text is restricted to lowercase prose; passwords and random strings get no help from a language prior.
- Compute was limited to free Kaggle GPUs, so the fine-tuning runs are short (under 4,000 examples, about 20% of the available training set). Results come from a single run, without confidence intervals.
- The model sometimes produces fluent but wrong sentences, which is risky wherever output is trusted without checking.

**Future work.** Real video with MediaPipe; self-supervised calibration without labels; passing the classifier's per-press probabilities instead of a single guess; beam search under a character-level noise model.

# 6. Conclusion

A small language model, fine-tuned for a few hours on free GPUs, does not learn keyboard geometry from raw hand-tracking coordinates. Paired with a trivial per-press classifier, it becomes a decoder for noisy keystrokes. On held-out text it reads a third of sentences exactly from hand motion alone, and cuts word errors by 60% compared with the classifier, after five hours of training on free hardware. Splitting the job, with geometry handled by a cheap model and language by an LLM, is what made it work. The main open question is whether these numbers survive real video.

# Reproducibility

```
python3 -I scripts/sentences.py raw/ data/   # Gutenberg -> sentences
python3 -I scripts/sim.py data/              # simulated hand-tracking logs
python3 -I scripts/baseline.py data/         # kNN baseline
python3 -I scripts/hint.py data/             # per-press classifier guesses
kaggle/launch.sh push                        # fine-tune + evaluate on Kaggle 2xT4
kaggle/launch.sh fetch                       # results.json, predictions, LoRA adapter
```
