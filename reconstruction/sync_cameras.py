"""Frame-sync multiple cameras from their audio, then trim and export without audio.

The Osmo Action cameras are not genlocked: each starts at a different moment and
its clock runs at a slightly different rate (a few ppm, i.e. a few ms per
10 min). This script does the software equivalent of genlock:

1. Cross-correlates each camera's audio with a reference camera to get the start
   offset (whole recording, 4 kHz), then refines it at 48 kHz in 10 s windows
   every 20 s across the overlap and fits offset + clock drift with a robust
   (Theil-Sen) line. Accuracy is a few ms: sound reaches cameras metres apart
   at slightly different times depending on where it comes from.
2. Re-times every video onto the reference camera's clock
   (ref_time = offset + cam_time * (1 + drift)) and resamples it to the common
   frame rate with nearest-frame selection, so frame N of every output file
   shows the same instant to within half a frame (8.3 ms at 59.94 fps).
3. Trims all outputs to the same start time and length, removes audio, and
   re-encodes with VideoToolbox HEVC 10-bit at the source bitrate.

Usage:
    python sync_cameras.py --ref blue_rod --start 70 --out "synced" \\
        black_floor="Black Camera_Floor.MP4" blue_rod="Blue Camera Rod.MP4" ...
    python sync_cameras.py ... --analyze-only      # just write sync.json

--start is in seconds on the reference camera's clock. Outputs are
<out>/<prefix>_<name>.MP4 plus <out>/sync.json with each camera's offset,
drift, source start frame and residual sub-frame phase.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

import video_io

FFMPEG = video_io.FFMPEG
COARSE_SR = 4000
FINE_SR = 48000
FINE_WINDOW_S = 10
FINE_STEP_S = 20


def read_audio(path, sr, start=None, dur=None):
    cmd = [FFMPEG, "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.4f}", "-t", f"{dur:.4f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    a = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()
    return a - a.mean()


def xcorr_lag(ref, other, sr, max_lag=None):
    """Seconds to add to `other`'s time to get `ref`'s time, with sub-sample refinement."""
    n = 1 << int(np.ceil(np.log2(len(ref) + len(other))))
    c = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(other, n)), n)
    lo = max_lag if max_lag is not None else len(other) - 1
    hi = max_lag if max_lag is not None else len(ref) - 1
    c = np.concatenate([c[-lo:], c[:hi + 1]])
    k = int(np.argmax(c))
    d = 0.0
    if 0 < k < len(c) - 1:
        y0, y1, y2 = c[k - 1], c[k], c[k + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    peak_ratio = float(c[k] / (np.partition(c, -200)[-200] + 1e-12))
    return (k + d - lo) / sr, peak_ratio


def robust_line(x, y):
    """Theil-Sen fit y = a + b*x after dropping points > 3 MAD from the median."""
    med = np.median(y)
    mad = np.median(np.abs(y - med)) * 1.4826 + 1e-6
    keep = np.abs(y - med) < 3 * mad + 0.002  # never reject within 2 ms of the median
    xs, ys = x[keep], y[keep]
    i, j = np.triu_indices(len(xs), 1)
    b = float(np.median((ys[j] - ys[i]) / (xs[j] - xs[i])))
    a = float(np.median(ys - b * xs))
    return a, b, keep


def analyze(cams, ref):
    """Return {name: dict(offset_at, drift, ...)} relative to the reference camera."""
    meta = {name: video_io.probe(path) for name, path in cams.items()}
    durations = {name: m[3] / m[2] for name, m in meta.items()}

    ref_coarse = read_audio(cams[ref], COARSE_SR)
    coarse = {}
    for name, path in cams.items():
        coarse[name], peak = (0.0, float("inf")) if name == ref else xcorr_lag(
            ref_coarse, read_audio(path, COARSE_SR), COARSE_SR)
        print(f"  {name:14s} coarse offset {coarse[name]:+9.4f} s  (peak ratio {peak:.1f})")

    # Overlap on the reference clock, then short fine windows across all of it.
    # Single windows scatter by a few ms because sound reaches cameras metres
    # apart at different times depending on where the source is, so the offset
    # and drift come from a robust line fit over many windows.
    t0 = max(coarse[n] for n in cams)
    t1 = min(coarse[n] + durations[n] for n in cams)
    windows = np.arange(t0 + 5, t1 - 5 - FINE_WINDOW_S, FINE_STEP_S)
    anchor = float((t0 + t1) / 2)
    ref_fine = {t: read_audio(cams[ref], FINE_SR, t, FINE_WINDOW_S) for t in windows}

    result = {}
    for name, path in cams.items():
        if name == ref:
            result[name] = {"offset_s": 0.0, "drift": 0.0, "ref_time_anchor": anchor,
                            "residual_rms_ms": 0.0, "windows_used": len(windows)}
            continue
        offs = np.array([
            coarse[name] + xcorr_lag(ref_fine[t], read_audio(path, FINE_SR, t - coarse[name], FINE_WINDOW_S),
                                     FINE_SR, max_lag=int(0.05 * FINE_SR))[0]
            for t in windows])
        offset, drift, keep = robust_line(windows - anchor, offs)
        rms = float(np.sqrt(np.mean((offs[keep] - offset - drift * (windows[keep] - anchor)) ** 2)) * 1000)
        result[name] = {"offset_s": float(offset), "drift": float(drift), "ref_time_anchor": anchor,
                        "residual_rms_ms": rms, "windows_used": int(keep.sum())}
        print(f"  {name:14s} offset {offset:+.5f} s at ref {anchor:.0f} s, drift {drift * 1e6:+.1f} ppm "
              f"({drift * 600 * 1000:+.2f} ms / 10 min), scatter {rms:.2f} ms, "
              f"{keep.sum()}/{len(windows)} windows")

    for name in cams:
        result[name].update(fps=float(meta[name][2]), duration_s=float(durations[name]), source=str(cams[name]))
    result["_overlap_ref_s"] = [float(t0), float(t1)]
    return result


def cam_time(sync, ref_t):
    """Reference-clock time -> this camera's own clock."""
    off = sync["offset_s"] + sync["drift"] * (ref_t - sync["ref_time_anchor"])
    return ref_t - off


def render(name, sync, start, n_frames, fps, out_path, bitrate):
    src_t = cam_time(sync, start)
    src_frame = int(round(src_t * sync["fps"]))
    phase_ms = (src_frame / sync["fps"] - src_t) * 1000
    seek = src_frame / sync["fps"]
    vf = f"setpts=(PTS-STARTPTS)*{1 + sync['drift']:.9f},fps={fps}:round=near"
    cmd = [FFMPEG, "-v", "error", "-y", "-hwaccel", "videotoolbox",
           "-ss", f"{seek:.6f}", "-i", sync["source"], "-an", "-vf", vf,
           "-frames:v", str(n_frames), "-c:v", "hevc_videotoolbox", "-profile:v", "main10",
           "-pix_fmt", "p010le", "-b:v", bitrate, "-tag:v", "hvc1",
           "-movflags", "+faststart", "-map_metadata", "-1", str(out_path)]
    print(f"  {name}: source frame {src_frame} ({seek:.3f} s), residual phase {phase_ms:+.2f} ms")
    subprocess.run(cmd, check=True)
    return {"source_start_frame": src_frame, "source_start_s": float(seek), "residual_phase_ms": float(phase_ms)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cams", nargs="+", help="name=path for each camera")
    p.add_argument("--ref", required=True, help="camera whose clock is the timeline")
    p.add_argument("--start", type=float, required=True, help="output start, seconds on the reference clock")
    p.add_argument("--end", type=float, help="output end on the reference clock (default: end of overlap)")
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="synced")
    p.add_argument("--fps", default="60000/1001")
    p.add_argument("--bitrate", default="75M")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()

    cams = dict(c.split("=", 1) for c in args.cams)
    assert args.ref in cams, f"--ref {args.ref} not among {list(cams)}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Audio sync:")
    sync = analyze(cams, args.ref)
    t0, t1 = sync.pop("_overlap_ref_s")
    end = min(args.end or t1, t1)
    start = max(args.start, t0)
    num, den = map(int, args.fps.split("/")) if "/" in args.fps else (float(args.fps), 1)
    fps = num / den
    n_frames = int((end - start) * fps) - 1  # 1-frame margin so the shortest camera still fills every frame
    summary = {"reference": args.ref, "fps": args.fps, "start_ref_s": start, "end_ref_s": end,
               "n_frames": n_frames, "cameras": sync}
    print(f"Timeline: ref {start:.2f}-{end:.2f} s, {n_frames} frames")

    if not args.analyze_only:
        for name in cams:
            path = out / f"{args.prefix}_{name}.MP4"
            sync[name].update(render(name, sync[name], start, n_frames, args.fps, path, args.bitrate))
            sync[name]["output"] = str(path)
    (out / "sync.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out / 'sync.json'}")


if __name__ == "__main__":
    main()
