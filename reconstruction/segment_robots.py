"""Segment each robot with SAM 2, prompted by its AprilTag detections.

Run detect_tags.py first; this reads output/<video_stem>/detections.csv.

With --coast-s S, frames between tag fixes are segmented too: each robot is
prompted from its previous mask (inflated bbox + centroid) for up to S seconds
after its last tag confirmation, with an IoU/area continuity gate that drops
the track rather than let it drift. robots.csv rows carry source=tag|coast.

With --sam3 WEIGHTS, a coasting robot whose mask stops being plausible -
vanished, or grown past 2.2x the largest tag-fix mask this robot has shown
in the window (40k px floor) - is checked by a SAM 3 concept query ("small
cylindrical robot") on a crop around its predicted box (pilot:
experiments/vej02_sam3_pilot.py), BEFORE the row is written, so a drifting
mask never reaches robots.csv: on a hit the prompt is re-grounded to the
SAM 3 box and the frame re-segmented, otherwise the track is dropped.
Plausible masks are never touched - re-grounding them shifts centroids
relative to the other camera's SAM 2 masks and breaks rod-pair
triangulation. On a hit the
prompt is re-grounded to the SAM 3 box and the frame re-segmented (kept only
if the new mask's size is credible vs the tag fix); on a miss the track is
dropped only when the mask is outright oversized - a normal-sized miss keeps
coasting, because SAM 3 cannot see robots buried in netting or motion blur
and that is not evidence of drift.

Usage:
    python segment_robots.py "TN Videos 09:23/4k_60fps/DJI_20260923141040_0003_D.MP4"
    python segment_robots.py VIDEO --stride 4 --model sam2.1_t.pt   # faster preview

How the prompt is built: each tag's homography maps tag coordinates (the tag
spans -1..1 on both axes, +y = up the robot) into the image. A region
around the tag that covers the whole robot is projected through it to get a SAM
box prompt, plus positive points on and just above the tag. If several tags
on the same robot are visible (see robots.json), their prompts are merged.

Outputs in output/<video_stem>/:
    masks/<frame>.png  uint8 label image: pixel value = robot index in legend.json
    legend.json        index -> robot name
    robots.csv         per frame, per robot: tags seen, bbox, area, centroid, SAM score
    segmented.mp4      half-res overlay video (--no-video to skip)
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics.models.sam import SAM2Predictor

import video_io

# Tag corners from pupil_apriltags, in tag coordinates.
TAG_CORNERS = np.float32([[-1, 1], [1, 1], [1, -1], [-1, -1]])

# Robot extent relative to each tag family, in tag units (x0, x1, y0, y1), and
# positive prompt points. Tuned on the 09/23 footage.
#   tag16h5 is on the side of the cylinder near its base.
#   tag25h9 covers most of the circular underside.
PROMPTS = {
    "tag16h5": {"region": (-3.5, 3.5, -1.8, 8.5), "points": [(0, 0), (0, 3)]},
    "tag25h9": {"region": (-1.6, 1.6, -1.6, 1.6), "points": [(0, 0)]},
}

PALETTE = [(0, 200, 0), (255, 80, 0), (0, 80, 255), (255, 0, 200),
           (0, 220, 220), (200, 200, 0), (120, 0, 255), (255, 160, 160)]

# A mask this big is never a robot at these camera ranges (the VEJ02 coast
# junk was 40k-550k px); used by the SAM 3 miss rule.
OVERSIZE_PX = 40_000


def load_robot_map(path):
    """robots.json: {"Robot 7": ["tag16h5:6", "tag16h5:7", ...], ...} -> {tag_key: robot}."""
    if not (path and Path(path).exists()):
        return {}
    return {tag: robot for robot, tags in json.loads(Path(path).read_text()).items() for tag in tags}


def load_detections(csv_path, tag_to_robot, min_tag_frames):
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    # A tag read in only a frame or two of a clip is almost always a tag16h5
    # false positive, even when its ID belongs to a known robot.
    tag_frames = defaultdict(int)
    for r in rows:
        tag_frames[f"{r['family']}:{r['tag_id']}"] += 1

    by_frame = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = f"{r['family']}:{r['tag_id']}"
        if tag_frames[key] < min_tag_frames:
            continue
        if tag_to_robot and key not in tag_to_robot:
            continue  # unlisted IDs are almost always tag16h5 false positives
        robot = tag_to_robot.get(key, key)
        by_frame[int(r["frame"])][robot].append((r["family"], key, np.float32(json.loads(r["corners"]))))
    return by_frame


def project(H, pts):
    pts = np.float32(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def largest_component(mask):
    """Drop stray specks SAM sometimes adds through the robot's lattice holes."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def sam3_verify(sam3, frame, box, crop_size, prompt):
    """Concept-query a crop around a predicted coast box.

    Returns the best matching box in full-frame coordinates (a hit), or None
    when SAM 3 sees no robot near the prediction (a miss).
    """
    h, w = frame.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(min(max(cx - crop_size / 2, 0), max(w - crop_size, 0)))
    y0 = int(min(max(cy - crop_size / 2, 0), max(h - crop_size, 0)))
    crop = frame[y0:y0 + crop_size, x0:x0 + crop_size]
    sam3.set_image(np.ascontiguousarray(crop[:, :, ::-1]))  # BGR -> RGB
    res = sam3(text=[prompt])[0]
    if res.boxes is None or len(res.boxes) == 0:
        return None
    best = None
    for b in res.boxes.xyxy.cpu().numpy():
        bb = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
        ix = max(0, min(bb[2], box[2]) - max(bb[0], box[0]))
        iy = max(0, min(bb[3], box[3]) - max(bb[1], box[1]))
        inter = ix * iy
        union = ((bb[2] - bb[0]) * (bb[3] - bb[1])
                 + (box[2] - box[0]) * (box[3] - box[1]) - inter)
        iou = inter / (union + 1e-9)
        bcx, bcy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        centered = box[0] <= bcx <= box[2] and box[1] <= bcy <= box[3]
        if (iou > 0.1 or centered) and (best is None or iou > best[0]):
            best = (iou, bb)
    return best[1] if best else None


def robot_prompt(tags, w, h):
    """Merge the box/point prompts from every tag seen on one robot."""
    corners_all, points = [], []
    for family, _, corners in tags:
        spec = PROMPTS.get(family)
        if spec is None:
            continue
        H = cv2.getPerspectiveTransform(TAG_CORNERS, corners)
        x0, x1, y0, y1 = spec["region"]
        corners_all.append(project(H, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
        points.extend(project(H, spec["points"]).tolist())
    if not corners_all:
        return None, None
    c = np.concatenate(corners_all)
    box = [max(c[:, 0].min(), 0), max(c[:, 1].min(), 0),
           min(c[:, 0].max(), w - 1), min(c[:, 1].max(), h - 1)]
    points = [p for p in points if 0 <= p[0] < w and 0 <= p[1] < h]
    return box, points


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", default="output")
    p.add_argument("--detections", help="defaults to <out>/<video_stem>/detections.csv")
    p.add_argument("--robots", default="robots.json", help="robot name -> list of tag keys")
    p.add_argument("--model", default="sam2.1_b.pt",
                   help="sam2.1_t/s/b/l.pt (tiny is fastest, large most accurate)")
    p.add_argument("--device", default="mps")
    p.add_argument("--stride", type=int, default=1, help="segment every Nth tagged frame")
    p.add_argument("--coast-s", type=float, default=0,
                   help="also segment untagged frames, prompting each robot from its previous "
                        "mask for up to this many seconds since its last tag fix")
    p.add_argument("--grid", type=int, default=0,
                   help="frame step for the coast grid (default: smallest gap between tagged frames)")
    p.add_argument("--sam3", default="",
                   help="SAM 3 weights (e.g. models/sam3.pt); enables coast-mode concept "
                        "verification: re-ground on a hit, drop a suspiciously grown mask on a miss")
    p.add_argument("--sam3-conf", type=float, default=0.5)
    p.add_argument("--sam3-crop", type=int, default=560, help="verification crop size, px")
    p.add_argument("--sam3-prompt", default="small cylindrical robot")
    p.add_argument("--min-tag-frames", type=int, default=3,
                   help="ignore tags read in fewer than this many frames of the clip")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    video = Path(args.video)
    out_dir = Path(args.out) / video.stem
    det_csv = Path(args.detections) if args.detections else out_dir / "detections.csv"
    if not det_csv.exists():
        raise SystemExit(f"{det_csv} not found - run detect_tags.py on this video first")

    by_frame = load_detections(det_csv, load_robot_map(args.robots), args.min_tag_frames)
    robots = sorted({r for f in by_frame.values() for r in f})
    legend = {i + 1: r for i, r in enumerate(robots)}  # 0 = background
    index = {r: i for i, r in legend.items()}
    w, h, fps, _ = video_io.probe(video)
    tagged = sorted(by_frame)
    if args.coast_s > 0 and tagged:
        step = args.grid or (int(min(np.diff(tagged))) if len(tagged) > 1 else 1)
        todo = sorted(set(range(tagged[0], tagged[-1] + 1, step)) | set(tagged))
    else:
        todo = tagged[::args.stride]
    todo_set = set(todo)
    coast_frames = int(args.coast_s * fps)
    print(f"{video.name}: {len(todo)} frames to segment "
          f"({len(tagged)} tagged, coast {args.coast_s:g} s), robots: {robots}")
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "legend.json").write_text(json.dumps(legend, indent=2))

    if not todo:
        print(f"{video.name}: no frames with robot detections, nothing to segment")
        return

    model_path = Path("models") / args.model
    predictor = SAM2Predictor(overrides=dict(
        model=str(model_path if model_path.exists() else args.model),
        task="segment", mode="predict", imgsz=1024, device=args.device, verbose=False, save=False))

    sam3 = None
    if args.sam3:
        from ultralytics.models.sam import SAM3SemanticPredictor
        sam3 = SAM3SemanticPredictor(overrides=dict(
            model=args.sam3, task="segment", mode="predict", conf=args.sam3_conf,
            device=args.device, verbose=False, save=False))
        print(f"   SAM 3 drift gate on: '{args.sam3_prompt}', conf {args.sam3_conf:g}")

    writer = None
    if not args.no_video:
        writer = video_io.H264Writer(out_dir / "segmented.mp4", min(fps, 30), (w // 2, h // 2))

    with open(out_dir / "robots.csv", "w", newline="") as fh:
        csv_w = csv.writer(fh)
        csv_w.writerow(["frame", "time_s", "robot", "tags", "x0", "y0", "x1", "y1",
                        "area_px", "cx", "cy", "sam_score", "source"])
        done = 0
        track = {}  # robot -> {mask, area, last_tag} for coast mode
        ref_area = {}  # robot -> largest tag-fix mask area seen in this window
        for idx, frame in video_io.frames(video, color=True, start_frame=todo[0] if todo else 0):
            if idx > todo[-1]:
                break
            if idx not in todo_set:
                continue

            # Prompts: tag homography where a tag was read, previous mask otherwise.
            prompts = {}
            for robot, tags in by_frame.get(idx, {}).items():
                box, points = robot_prompt(tags, w, h)
                if box is not None:
                    prompts[robot] = ("tag", tags, box, points)
            for robot, tr in list(track.items()):
                if robot in prompts:
                    continue
                if idx - tr["last_tag"] > coast_frames:
                    del track[robot]
                    continue
                ys, xs = np.nonzero(tr["mask"])
                mx, my = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
                hw, hh = 0.65 * (xs.max() - xs.min() + 20), 0.65 * (ys.max() - ys.min() + 20)
                box = [max(mx - hw, 0), max(my - hh, 0), min(mx + hw, w - 1), min(my + hh, h - 1)]
                prompts[robot] = ("coast", [], box, [[float(xs.mean()), float(ys.mean())]])
            if not prompts:
                continue

            predictor.set_image(frame)
            label = np.zeros((h, w), np.uint8)
            vis = frame.copy() if writer is not None else None

            def run_sam2(box, points):
                kw = {"bboxes": [box]}
                if points:
                    kw.update(points=[points], labels=[[1] * len(points)])
                res = predictor(**kw)[0]
                if res.masks is None or len(res.masks.data) == 0:
                    return None, 0, res
                mask = res.masks.data[0].cpu().numpy() > 0
                if mask.shape != (h, w):
                    mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                mask = largest_component(mask)
                return mask, int(mask.sum()), res

            def reground(hit):
                gx, gy = 0.15 * (hit[2] - hit[0]), 0.15 * (hit[3] - hit[1])
                rbox = [max(hit[0] - gx, 0), max(hit[1] - gy, 0),
                        min(hit[2] + gx, w - 1), min(hit[3] + gy, h - 1)]
                return run_sam2(rbox, [[(hit[0] + hit[2]) / 2, (hit[1] + hit[3]) / 2]])

            for robot, (source, tags, box, points) in prompts.items():
                mask, area, res = run_sam2(box, points)
                regrounded = False
                if source == "coast":
                    tr = track[robot]
                    ref = max(ref_area.get(robot, 0), 1)
                    # SAM 3 steps in only when the mask is no longer a plausible
                    # robot: vanished, or bigger than this robot has ever credibly
                    # appeared (with an absolute floor). Plausible masks are never
                    # touched - re-grounding them shifts centroids relative to the
                    # other camera's SAM 2 masks and breaks rod-pair crossings.
                    if sam3 is not None and (
                            area == 0 or area > max(OVERSIZE_PX, 2.2 * ref)):
                        rescued = False
                        hit = sam3_verify(sam3, frame, box, args.sam3_crop, args.sam3_prompt)
                        if hit is not None:
                            m2, a2, r2 = reground(hit)
                            if m2 is not None and 0.25 * ref < a2 < 4.0 * ref:
                                mask, area, res = m2, a2, r2
                                regrounded = rescued = True
                        if not rescued:
                            # No credible robot where the mask claims one: drift.
                            del track[robot]
                            continue
                    if mask is None:
                        continue
                    if not regrounded:
                        # Continuity gate: a coasted mask must still look like the same object.
                        inter = int((mask & tr["mask"]).sum())
                        iou = inter / (area + tr["area"] - inter + 1e-9)
                        if area == 0 or iou < 0.25 or not 0.35 < area / tr["area"] < 2.8:
                            del track[robot]
                            continue
                    tr.update(mask=mask, area=area)
                else:
                    if sam3 is not None and mask is not None and area > max(
                            4 * OVERSIZE_PX, 4 * ref_area.get(robot, 0)):
                        # Even a tag-prompted mask can balloon onto the netting; the
                        # decoded tag means the robot is visible, so SAM 3 should hit.
                        hit = sam3_verify(sam3, frame, box, args.sam3_crop, args.sam3_prompt)
                        if hit is None:
                            continue  # garbage mask either way - write nothing
                        mask, area, res = reground(hit)
                    if mask is None:
                        continue
                    if area:
                        ref_area[robot] = max(ref_area.get(robot, 0), area)
                        track[robot] = {"mask": mask, "area": area, "last_tag": idx}
                label[mask] = index[robot]

                ys, xs = np.nonzero(mask)
                score = float(res.boxes.conf[0]) if res.boxes is not None and len(res.boxes) else float("nan")
                if len(xs):
                    csv_w.writerow([idx, round(idx / fps, 4), robot, " ".join(t[1] for t in tags),
                                    xs.min(), ys.min(), xs.max(), ys.max(), len(xs),
                                    round(xs.mean(), 1), round(ys.mean(), 1), round(score, 3), source])
                if vis is not None:
                    color = np.array(PALETTE[(index[robot] - 1) % len(PALETTE)])
                    vis[mask] = (0.45 * vis[mask] + 0.55 * color).astype(np.uint8)
                    for _, _, corners in tags:
                        cv2.polylines(vis, [corners.astype(int)], True, (255, 255, 255), 6)
                    if len(xs):
                        cv2.putText(vis, robot, (int(xs.min()), max(int(ys.min()) - 20, 60)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, tuple(int(c) for c in color), 7, cv2.LINE_AA)
            predictor.reset_image()

            cv2.imwrite(str(mask_dir / f"{idx:06d}.png"), label)
            if writer is not None:
                writer.write(cv2.resize(vis, (w // 2, h // 2)))
            done += 1
            if done % 25 == 0:
                print(f"   {done}/{len(todo)} frames")
                (out_dir / "progress.json").write_text(json.dumps({"frame": done, "total": len(todo), "done": False}))

    if writer is not None:
        writer.release()
    (out_dir / "progress.json").write_text(json.dumps({"frame": len(todo), "total": len(todo), "done": True}))
    print(f"   wrote {out_dir}")


if __name__ == "__main__":
    main()
