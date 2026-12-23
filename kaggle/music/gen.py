# Generates the launch-video music bed with MusicGen on Kaggle.
import torch, numpy as np, scipy.io.wavfile as wav
from transformers import AutoProcessor, MusicgenForConditionalGeneration
dev = "cuda" if torch.cuda.is_available() else "cpu"
name = "facebook/musicgen-medium" if dev == "cuda" else "facebook/musicgen-small"
print("device", dev, name, flush=True)
proc = AutoProcessor.from_pretrained(name)
model = MusicgenForConditionalGeneration.from_pretrained(name).to(dev)
prompts = [
  "modern minimal electronic tech launch music, 120 bpm, tight punchy drums, glossy synth plucks, deep sub bass, confident and bright, builds then drops, clean mix",
  "upbeat polished electronic product reveal, 120 bpm, crisp hi-hats, warm analog synth arpeggio, punchy kick, optimistic, energetic, no vocals",
]
torch.manual_seed(7)
for i, p in enumerate(prompts):
    x = proc(text=[p], padding=True, return_tensors="pt").to(dev)
    with torch.no_grad():
        a = model.generate(**x, do_sample=True, guidance_scale=3.5, max_new_tokens=1500)
    sr = model.config.audio_encoder.sampling_rate
    y = a[0, 0].float().cpu().numpy(); y = y / (np.abs(y).max() + 1e-6) * 0.89
    wav.write(f"/kaggle/working/bgm_{i}.wav", sr, (y * 32767).astype(np.int16))
    print("wrote", i, len(y) / sr, "s", flush=True)
