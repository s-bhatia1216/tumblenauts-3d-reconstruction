"""Parabola timeline + inter-camera sync from the flight audio.

1. Per file: 8 kHz mono audio -> RMS loudness envelope (2 Hz, dB).
2. Per camera pair (vs reference camera, per half): offset from raw-audio
   cross-correlation in several windows (engine noise is common-mode), seeded
   by the filename start times.
3. On the reference camera: detect engine bursts (pull-up / pull-out) and the
   short quiet valleys between burst pairs = the 0g windows.

Outputs output/flight_sync/{envelopes.json,sync.json,parabolas.json}.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
OUT = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction/output/flight_sync")
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH = Path("/private/tmp/claude-501/-Users-sonalbhatia-Desktop-tumblenauts/6e92e705-809c-4e59-9fe9-5ccd7bcdeda7/scratchpad/wavs")
SCRATCH.mkdir(exist_ok=True)
FFMPEG = "/Users/sonalbhatia/miniconda3/envs/cos429/bin/ffmpeg"
SR = 8000
REF = "Blue"            # reference camera per half

CAMS = {"Blue": "blue_rod", "Pink": "pink_rod", "BluePolka": "blue_polka",
        "PinkPolka": "pink_polka", "BlackPolka": "black_polka", "Black": "body_cam"}


def start_seconds(stem):
    ts = stem.split("_")[1]            # DJI_20261120031933_0008_D -> 20261120031933
    return int(ts[8:10]) * 3600 + int(ts[10:12]) * 60 + int(ts[12:14])


def load_audio(f):
    wav = SCRATCH / (f.stem + ".wav")
    if not wav.exists():
        subprocess.run([FFMPEG, "-v", "quiet", "-i", str(f), "-ac", "1", "-ar", str(SR),
                        str(wav), "-y"], check=True)
    _, x = wavfile.read(wav)
    return x.astype(np.float32) / 32768.0


def envelope_db(x, win_s=0.5):
    w = int(SR * win_s)
    n = len(x) // w
    e = np.sqrt(np.mean(x[:n * w].reshape(n, w) ** 2, axis=1))
    return 20 * np.log10(e + 1e-6)


def xcorr_offset(xa, xb, guess_s, win_s=40.0, search_s=25.0, centers=(0.25, 0.5, 0.75)):
    """Offset o such that b(t) ~ a(t + o): positive = b starts later in a's clock.
    Windows are taken at fractions of the shorter file; guess_s seeds the search."""
    offs = []
    for c in centers:
        ta = c * (len(xa) / SR)
        tb = ta - guess_s
        if tb < 5 or (tb + win_s) * SR > len(xb) or (ta + win_s + search_s) * SR > len(xa):
            continue
        b = xb[int(tb * SR):int((tb + win_s) * SR)]
        a0 = max(int((ta - search_s) * SR), 0)
        a = xa[a0:int((ta + win_s + search_s) * SR)]
        if len(a) < len(b) + SR:
            continue
        corr = fftconvolve(a, b[::-1], mode="valid")
        corr /= (np.std(a) * np.std(b) * len(b) + 1e-9)
        k = int(np.argmax(corr))
        offs.append((a0 + k) / SR - tb)   # o = t_a - t_b for the matched window
    return offs


def bursts_and_valleys(db, dt=0.5):
    """Engine bursts (loud >= median+5 dB, 12..45 s) and 0g valleys between
    burst pairs separated by 12..32 s."""
    med = np.median(db)
    loud = db > med + 5.0
    # close small gaps
    runs, i = [], 0
    while i < len(loud):
        if loud[i]:
            j = i
            while j < len(loud) and (loud[j] or (j + int(4 / dt) < len(loud)
                                                 and loud[j:j + int(4 / dt)].any())):
                j += 1
            runs.append((i * dt, j * dt))
            i = j
        else:
            i += 1
    bursts = [(a, b) for a, b in runs if 10 <= b - a <= 50]
    valleys = []
    for (a1, b1), (a2, b2) in zip(bursts, bursts[1:]):
        gap = a2 - b1
        if 10 <= gap <= 35:
            valleys.append({"start": round(b1, 1), "end": round(a2, 1),
                            "dur": round(gap, 1)})
    return bursts, valleys


def main():
    halves = {}
    for folder in CAMS:
        files = sorted(f for f in (ROOT / folder).glob("*.MP4")
                       if f.stat().st_size > 1e9)
        for h, f in enumerate(files):
            halves.setdefault(h, {})[folder] = f

    report = {"sr": SR, "halves": {}}
    for h, group in sorted(halves.items()):
        print(f"== half {h + 1}", flush=True)
        ref_file = group[REF]
        xref = load_audio(ref_file)
        ref_start = start_seconds(ref_file.stem)
        entry = {"reference": f"{REF}/{ref_file.name}", "offsets_s": {}, "parabolas": []}
        for folder, f in group.items():
            if folder == REF:
                entry["offsets_s"][CAMS[folder]] = {"offset": 0.0, "spread": 0.0,
                                                    "file": f.name}
                continue
            x = load_audio(f)
            guess = start_seconds(f.stem) - ref_start
            offs = xcorr_offset(xref, x, guess)
            if not offs:
                entry["offsets_s"][CAMS[folder]] = {"offset": None, "file": f.name}
                print(f"   {CAMS[folder]}: xcorr failed (guess {guess})", flush=True)
                continue
            med = float(np.median(offs))
            spread = float(np.max(np.abs(np.array(offs) - med))) if len(offs) > 1 else 0.0
            entry["offsets_s"][CAMS[folder]] = {
                "offset": round(med, 3), "spread": round(spread, 3),
                "guess_from_filenames": guess, "n_windows": len(offs), "file": f.name}
            print(f"   {CAMS[folder]}: offset {med:+.3f} s (filename guess {guess:+d}, "
                  f"{len(offs)} windows, spread {spread:.3f} s)", flush=True)
        db = envelope_db(xref)
        bursts, valleys = bursts_and_valleys(db)
        entry["n_bursts"] = len(bursts)
        entry["parabolas"] = valleys
        (OUT / f"envelope_half{h + 1}.json").write_text(json.dumps(
            {"file": ref_file.name, "dt_s": 0.5, "db": np.round(db, 1).tolist()}))
        print(f"   reference envelope: {len(bursts)} engine bursts, "
              f"{len(valleys)} candidate 0g valleys", flush=True)
        for v in valleys:
            print(f"      0g  {v['start']:7.1f} - {v['end']:7.1f}  ({v['dur']} s)", flush=True)
        report["halves"][f"half{h + 1}"] = entry
    (OUT / "sync.json").write_text(json.dumps(report, indent=2))
    print("SYNC DONE", flush=True)


if __name__ == "__main__":
    main()
