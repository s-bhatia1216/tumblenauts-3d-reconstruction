"""Transcribe every flight video's audio with word timestamps (whisper base).

Writes output/flight_audio/<folder>__<stem>.json and prints per-file progress
with counts of key cue words (injection / parabola / pull / mark).
"""
import json
import subprocess
import time
from pathlib import Path

import whisper

ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
OUT = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction/output/flight_audio")
OUT.mkdir(parents=True, exist_ok=True)
WAV = Path("/private/tmp/claude-501/-Users-sonalbhatia-Desktop-tumblenauts/6e92e705-809c-4e59-9fe9-5ccd7bcdeda7/scratchpad/tmp_flight_audio.wav")
FFMPEG = "/Users/sonalbhatia/miniconda3/envs/cos429/bin/ffmpeg"

PROMPT = ("Zero-g parabolic flight recording. Cues spoken: Mark, session start. "
          "Mark, parabola five. Mark, sync one. Holding robot Z-three, Pembroke. "
          "PA calls: pull up. Thirty. Forty. Injection. Twenty. Thirty. Pull out. Steady flight.")

model = whisper.load_model("base")
files = sorted(ROOT.rglob("*.MP4"), key=lambda f: (f.stat().st_size < 1e9, f.name))
print(f"{len(files)} files", flush=True)
for f in files:
    out = OUT / f"{f.parent.name}__{f.stem}.json"
    if out.exists():
        print(f"skip {out.name}", flush=True)
        continue
    subprocess.run([FFMPEG, "-v", "quiet", "-i", str(f), "-ac", "1", "-ar", "16000",
                    str(WAV), "-y"], check=True)
    t0 = time.time()
    r = model.transcribe(str(WAV), word_timestamps=True, fp16=False, language="en",
                         initial_prompt=PROMPT)
    segs = [{"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"],
             "words": [{"w": w["word"].strip(), "t": round(w["start"], 2)} for w in s["words"]]}
            for s in r["segments"]]
    out.write_text(json.dumps({"video": str(f), "segments": segs}))
    hits = {}
    for s in segs:
        for w in s["words"]:
            lw = w["w"].lower().strip(".,!?")
            if lw in ("injection", "parabola", "mark") or lw.startswith("pull"):
                hits.setdefault(lw, []).append(w["t"])
    summary = {k: len(v) for k, v in hits.items()}
    inj = [round(t) for t in hits.get("injection", [])][:35]
    print(f"{out.name}: {time.time()-t0:.0f}s transcribe, cue counts {summary}, "
          f"injection at {inj}", flush=True)
print("TRANSCRIPTION DONE", flush=True)
