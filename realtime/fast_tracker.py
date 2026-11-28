"""Fast AprilTag tracking for real-time use: crops around predicted tags + periodic full scans.

The offline pipeline (detect_tags.py) runs the full detector on every 4K frame,
about 0.5-2 frames per second. Robots move only a few pixels between frames,
so this tracker:
  1. predicts each known tag's position (constant pixel velocity),
  2. runs the detector only on a full-resolution crop around that prediction,
  3. scans the full frame for new or re-appearing robots, spread over several
     frames as horizontal bands (--scan-bands) so no single frame stalls; a
     new scan starts every --scan-every frames, sooner when a tag is lost.
Each fix becomes a metric robot centre (tag PnP, lens from tracks/error_model.json)
and robot-robot distances, the inputs the safety filters need.

Sources: a video file (hardware decode) or a live camera index (OpenCV).

Benchmark against the offline full-rate detections:
    python realtime/fast_tracker.py --video "<synced video>" --start-s 300 --seconds 60 \\
        --compare output/2026-09-29_blue_rod/detections.csv
Live:
    python realtime/fast_tracker.py --camera 0
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from pupil_apriltags import Detector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
import video_io  # noqa: E402
from calibrate_from_tags import tag_object_points  # noqa: E402
from detect_tags import side_length  # noqa: E402


class Track:
    __slots__ = ("key", "corners", "vel", "last_frame", "misses")

    def __init__(self, key, corners, frame):
        self.key, self.corners, self.vel = key, corners, np.zeros(2)
        self.last_frame, self.misses = frame, 0


class FastTagTracker:
    def __init__(self, robots_json, error_model_json, rig_json, scan_every=30, crop_scale=5.0,
                 min_side=20.0, min_margin=10.0, threads=4, size=(3840, 2160), scan_bands=4):
        robots = json.loads(Path(robots_json).read_text())
        self.t2r = {t: r for r, tags in robots.items() for t in tags}
        em = json.loads(Path(error_model_json).read_text())
        rig = json.loads(Path(rig_json).read_text())["robots"]
        f, k1, k2 = em["lens"]["f_px"], em["lens"]["k1"], em["lens"]["k2"]
        self.K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        self.D = np.array([k1, k2, 0, 0, 0], float)
        self.objp = {"tag16h5": np.float64(tag_object_points("tag16h5", rig["tag16h5_size_m"] * 1000, 0, 0, False) / 1000),
                     "tag25h9": np.float64(tag_object_points("tag25h9", 0, rig["tag25h9_size_m"] * 1000, 0, False) / 1000)}
        self.offsets = {"tag16h5": rig["enclosure_diameter_m"] / 2, "tag25h9": rig["enclosure_height_m"] / 2}
        # one detector per family (a combined detector loses tag25h9 reads)
        self.full = [Detector(families=fam, nthreads=threads, quad_decimate=1.0, refine_edges=1,
                              decode_sharpening=0.25) for fam in ("tag16h5", "tag25h9")]
        self.crop = [Detector(families=fam, nthreads=1, quad_decimate=1.0, refine_edges=1,
                              decode_sharpening=0.25) for fam in ("tag16h5", "tag25h9")]
        self.scan_every, self.crop_scale, self.scan_bands = scan_every, crop_scale, scan_bands
        self.band = None  # index of the band to scan this frame, None = no scan in progress
        self.min_side, self.min_margin = min_side, min_margin
        self.tracks = {}
        self.frame_no = 0
        self.last_scan = -10 ** 9
        self.size = size

    def _accept(self, d, offset=(0, 0)):
        if d.hamming != 0 or d.decision_margin < self.min_margin:
            return None
        key = f"{d.tag_family.decode()}:{d.tag_id}"
        if key not in self.t2r:
            return None
        c = d.corners + np.asarray(offset, float)
        return (key, c) if side_length(c) >= self.min_side else None

    def _detect(self, detectors, img, offset=(0, 0)):
        out = {}
        for det in detectors:
            for d in det.detect(img):
                a = self._accept(d, offset)
                if a:
                    out[a[0]] = a[1]
        return out

    def process(self, gray):
        """Track tags in one frame. Returns ({tag_key: corners}, {robot: centre_m}, did_full_scan)."""
        n = self.frame_no
        H, W = gray.shape
        found = {}
        self.viz = {"crops": [], "band": None}
        # 1) crops around predicted tags
        for key, tr in list(self.tracks.items()):
            pred = tr.corners + tr.vel * (n - tr.last_frame)
            c = pred.mean(0)
            half = int(max(48, self.crop_scale * side_length(pred) / 2 + 4 * np.linalg.norm(tr.vel)))
            x0, y0 = int(max(0, c[0] - half)), int(max(0, c[1] - half))
            x1, y1 = int(min(W, c[0] + half)), int(min(H, c[1] + half))
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue
            self.viz["crops"].append((x0, y0, x1, y1))
            dets = self._detect(self.crop, np.ascontiguousarray(gray[y0:y1, x0:x1]), (x0, y0))
            found.update(dets)
        lost = [k for k in self.tracks if k not in found]
        # 2) full-frame scan, one horizontal band per frame (bands overlap so tags on a seam are found)
        if self.band is None and ((n - self.last_scan >= self.scan_every)
                                  or (bool(lost) and n - self.last_scan >= self.scan_every // 4)):
            self.band, self.last_scan = 0, n
        full = self.band is not None
        if full:
            bh = H // self.scan_bands
            y0 = max(0, self.band * bh - 80)
            y1 = min(H, (self.band + 1) * bh + 80)
            self.viz["band"] = (y0, y1)
            dets = self._detect(self.full, np.ascontiguousarray(gray[y0:y1]), (0, y0))
            found.update({k: v for k, v in dets.items() if k not in found})
            self.band = self.band + 1 if self.band + 1 < self.scan_bands else None
        # 3) update tracks
        for key, c in found.items():
            tr = self.tracks.get(key)
            if tr is None:
                self.tracks[key] = Track(key, c, n)
            else:
                dt = max(1, n - tr.last_frame)
                v = (c - tr.corners) / dt
                tr.vel = 0.5 * tr.vel + 0.5 * v
                tr.corners, tr.last_frame, tr.misses = c, n, 0
        for key in lost:
            if key in found:
                continue
            tr = self.tracks[key]
            tr.misses += 1
            if tr.misses > 10:
                del self.tracks[key]
        self.frame_no += 1
        return found, self.robot_centres(found), full

    def robot_centres(self, found):
        acc = defaultdict(list)
        for key, c in found.items():
            fam = key.split(":")[0]
            ok, rv, tv = cv2.solvePnP(self.objp[fam], c, self.K, self.D, flags=cv2.SOLVEPNP_IPPE)
            if ok:
                t = tv.ravel()
                acc[self.t2r[key]].append(t + self.offsets[fam] * t / np.linalg.norm(t))
        return {r: np.mean(v, axis=0) for r, v in acc.items()}


COL = {"Robot A (tags 0-2)": (86, 71, 59), "Robot B (tags 3-5)": (140, 60, 210), "Robot 7": (34, 110, 228)}
SHORT = {"Robot A (tags 0-2)": "Robot A", "Robot B (tags 3-5)": "Robot B", "Robot 7": "Robot 7"}


def annotate(gray, tracker, found, centres, times, fps, idx):
    """Half-resolution overlay: crop boxes, scan band, tags, distances and timing."""
    s = 1280 / gray.shape[1]
    img = cv2.cvtColor(cv2.resize(gray, (1280, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    band = tracker.viz.get("band")
    if band:
        over = img.copy()
        cv2.rectangle(over, (0, int(band[0] * s)), (1279, int(band[1] * s)), (0, 200, 255), -1)
        img = cv2.addWeighted(over, 0.18, img, 0.82, 0)
    for x0, y0, x1, y1 in tracker.viz.get("crops", []):
        cv2.rectangle(img, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (90, 200, 90), 1)
    for key, c in found.items():
        robot = tracker.t2r[key]
        col = COL.get(robot, (255, 255, 255))
        cv2.polylines(img, [(c * s).astype(np.int32)], True, col, 3)
        x, y = (c.mean(0) * s).astype(int)
        cv2.putText(img, SHORT.get(robot, robot), (x - 30, int(c[:, 1].min() * s) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, col, 2, cv2.LINE_AA)
    # panel
    cv2.rectangle(img, (0, 0), (430, 150), (25, 25, 25), -1)
    ms = times[-1]
    budget = 1000 / fps
    recent = np.array(times[-int(fps):])
    hz = 1000 / max(recent.mean(), 1e-3)
    lines = [f"frame {idx}   t = {idx / fps:6.2f} s",
             f"tracker {ms:5.1f} ms   camera frame every {budget:4.1f} ms",
             f"last 1 s: {hz:5.0f} Hz ({'keeping up' if hz >= fps else 'every ' + str(int(np.ceil(fps / hz))) + ' frames'})"]
    names = sorted(centres)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            lines.append(f"{SHORT[a]} - {SHORT[b]}: {np.linalg.norm(centres[a] - centres[b]):.2f} m")
    for k, line in enumerate(lines[:6]):
        cv2.putText(img, line, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    # timing bar: green = within one camera frame, red = over
    w = int(min(ms / (2 * budget), 1.0) * 410)
    cv2.rectangle(img, (10, 140), (420, 146), (70, 70, 70), -1)
    cv2.rectangle(img, (10, 140), (10 + w, 146), (60, 190, 60) if ms <= budget else (60, 60, 220), -1)
    cv2.putText(img, "green boxes: tag search crops   orange band: full-frame scan in progress",
                (10, 708), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    return img


def load_reference(path, t2r, first, last):
    rows = list(csv.DictReader(open(path)))
    counts = Counter(f"{r['family']}:{r['tag_id']}" for r in rows)
    ref = defaultdict(dict)
    for r in rows:
        f = int(r["frame"])
        k = f"{r['family']}:{r['tag_id']}"
        if first <= f <= last and k in t2r and counts[k] >= 3:
            ref[f][k] = np.float64(json.loads(r["corners"]))
    return ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--camera", type=int, help="live camera index (OpenCV)")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--compare", help="offline detections.csv to benchmark against")
    ap.add_argument("--scan-every", type=int, default=30, help="frames between the starts of full-frame scans")
    ap.add_argument("--scan-bands", type=int, default=4, help="frames each full scan is spread over")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="realtime/out")
    ap.add_argument("--render", help="write an annotated MP4 of the tracker at work (timing excludes drawing)")
    args = ap.parse_args()

    tracker = FastTagTracker(ROOT / "robots.json", ROOT / "tracks" / "error_model.json",
                             ROOT / "rigs" / "2026-10-15_arena.json", scan_every=args.scan_every,
                             threads=args.threads, scan_bands=args.scan_bands)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.camera is not None:  # live mode: print robot distances as they come
        cap = cv2.VideoCapture(args.camera)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            found, centres, _ = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            ms = (time.perf_counter() - t0) * 1000
            names = sorted(centres)
            d = [f"{a[-1]}-{b[-1]} {np.linalg.norm(centres[a] - centres[b]):.2f}m"
                 for i, a in enumerate(names) for b in names[i + 1:]]
            print(f"{ms:5.1f} ms  robots {len(centres)}  " + "  ".join(d), flush=True)
        return

    from tqdm import tqdm
    w, h, fps, _ = video_io.probe(args.video)
    first, last = int(args.start_s * fps), int((args.start_s + args.seconds) * fps)
    ref = load_reference(args.compare, tracker.t2r, first, last) if args.compare else {}
    times, decode_times, scans, scan_flags = [], [], 0, []
    recall_hits = recall_total = 0
    centre_err, dist_err = [], []
    log = open(out / "fast_tracker_log.csv", "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["frame", "ms", "full_scan", "n_tags", "robots"])
    writer = None
    if args.render:
        writer = video_io.H264Writer(args.render, fps, (1280, 720))
    t_dec = time.perf_counter()
    for idx, gray in tqdm(video_io.frames(args.video, start_frame=first), total=last - first + 1,
                          desc="fast tracker", unit="fr"):
        if idx > last:
            break
        decode_times.append((time.perf_counter() - t_dec) * 1000)
        t0 = time.perf_counter()
        found, centres, full = tracker.process(gray)
        times.append((time.perf_counter() - t0) * 1000)
        scans += int(full)
        scan_flags.append(full)
        lw.writerow([idx, round(times[-1], 2), int(full), len(found), " ".join(sorted(centres))])
        if writer is not None:
            writer.write(annotate(gray, tracker, found, centres, times, fps, idx))
        if idx in ref:
            for k, c in ref[idx].items():
                recall_total += 1
                if k in found:
                    recall_hits += 1
                    centre_err.append(float(np.linalg.norm(found[k].mean(0) - c.mean(0))))
            ref_c = tracker.robot_centres(ref[idx])
            names = sorted(set(ref_c) & set(centres))
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    dist_err.append(float(np.linalg.norm(centres[a] - centres[b]) - np.linalg.norm(ref_c[a] - ref_c[b])))
        t_dec = time.perf_counter()
    log.close()
    if writer is not None:
        writer.release()
    t = np.array(times)
    res = {
        "video": args.video, "frames": int(len(t)), "fps_source": fps,
        "process_ms": {"median": float(np.median(t)), "p95": float(np.percentile(t, 95)), "max": float(t.max()),
                       "mean": float(t.mean())},
        "crop_only_frames_ms": {"median": float(np.median(t[~np.array(scan_flags)])),
                                "p95": float(np.percentile(t[~np.array(scan_flags)], 95))},
        "full_scan_frames_ms": {"median": float(np.median(t[np.array(scan_flags)]))} if any(scan_flags) else None,
        "decode_ms_median": float(np.median(decode_times)),
        "sustained_hz": float(1000 / (t.mean() + np.median(decode_times))),
        "full_scans": int(scans),
        "recall_vs_offline": recall_hits / recall_total if recall_total else None,
        "offline_detections_compared": recall_total,
        "centre_error_px": {"median": float(np.median(centre_err)), "p95": float(np.percentile(centre_err, 95))}
        if centre_err else None,
        "robot_distance_diff_m": {"median_abs": float(np.median(np.abs(dist_err))),
                                  "p95_abs": float(np.percentile(np.abs(dist_err), 95)), "n": len(dist_err)}
        if dist_err else None,
    }
    (out / "benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
