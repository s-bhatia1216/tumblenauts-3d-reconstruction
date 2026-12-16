"""Stage 1 of the annotated bench-demo video: re-track the raw demo footage and
segment each recognised robot.

The raw frames are the ones the live loop processed, so re-running the same
tracker reproduces its tag fixes. Each robot whose tags are read gets a SAM 2.1
mask, prompted from the tag (a point on the tag, a point one half body height
above it, background points around the expected body box). Every other frame is
segmented; the frame in between reuses the mask shifted by the tag's motion.
Nothing here talks to the robots.

Output: a pickle with, per frame, the tag corners, robot centres (camera frame,
m), tag poses and mask outlines.
"""
import argparse, json, pickle, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realtime"))
from fast_tracker import FastTagTracker  # noqa: E402


def clean(mask, kk):
    a = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    a = cv2.morphologyEx(a, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    cs, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cs, key=cv2.contourArea) if cs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="realtime/out/vision_demo/demo_alpine_baja_raw.mp4")
    ap.add_argument("--pair", nargs=2, default=["Alpine (Z2)", "Baja (Z8)"])
    ap.add_argument("--robots", default="robots_zerog.json")
    ap.add_argument("--rig", default="rigs/vej02_robot_geometry.json")
    ap.add_argument("--sam", default="models/sam2.1_b.pt")
    ap.add_argument("--every", type=int, default=2, help="segment every n-th frame")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="realtime/out/vision_demo/seg.pkl")
    ap.add_argument("--progress", default="realtime/out/vision_demo/annotate_progress.log")
    a = ap.parse_args()

    from ultralytics import SAM
    names = a.pair
    allmap = json.loads((ROOT / a.robots).read_text())
    tmp = Path(tempfile.mkdtemp()) / "pair.json"
    tmp.write_text(json.dumps({n: allmap[n] for n in names}))
    rig = json.loads((ROOT / a.rig).read_text())
    rig = rig.get("robots", rig)
    rigf = tmp.with_name("rig.json")
    rigf.write_text(json.dumps({"robots": rig}))
    cap = cv2.VideoCapture(str(ROOT / a.raw))
    W, H, N = int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
    tr = FastTagTracker(tmp, ROOT / "tracks/error_model.json", rigf, size=(W, H))
    f = 0.72 * W                                   # same assumed focal as the live run
    tr.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    tr.D = np.zeros(5)
    Dm, Hm = rig["enclosure_diameter_m"], rig["enclosure_height_m"]
    sam = SAM(str(ROOT / a.sam))
    prog = open(ROOT / a.progress, "w")

    frames, last = [], {}                          # last: name -> (frame, tag uv, contour)
    t0 = time.time()
    n_sam = n_fallback = 0
    for k in range(N):
        ok, frame = cap.read()
        if not ok:
            break
        found, centres, _ = tr.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        tags, poses, uv = {}, {}, {}
        for key, c in found.items():
            tags[key] = c.astype(np.float32)
            fam = key.split(":")[0]
            okp, rv, tv = cv2.solvePnP(tr.objp[fam], c, tr.K, tr.D, flags=cv2.SOLVEPNP_IPPE)
            if okp:
                poses[key] = (rv.ravel().astype(np.float32), tv.ravel().astype(np.float32))
            uv.setdefault(tr.t2r[key], []).append(c.mean(0))
        uv = {n: np.mean(v, axis=0) for n, v in uv.items() if n in centres}
        masks = {}
        who = [n for n in names if n in uv]
        if who and k % a.every == 0:
            box = {}
            for n in who:
                z = centres[n][2]
                dpx, hpx = f * Dm / z, f * Hm / z
                u, v = uv[n]
                box[n] = (u - 1.1 * dpx, v - 1.25 * hpx, u + 1.1 * dpx, v + 0.6 * hpx, dpx, hpx)
            # one crop around every visible robot keeps the model's pixels on them
            x0 = int(max(0, min(b[0] for b in box.values()) - 40)); y0 = int(max(0, min(b[1] for b in box.values()) - 40))
            x1 = int(min(W, max(b[2] for b in box.values()) + 40)); y1 = int(min(H, max(b[3] for b in box.values()) + 40))
            crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
            off = np.array([x0, y0])
            lim = np.array([x1 - x0 - 1, y1 - y0 - 1])
            P, L = [], []
            for n in who:
                bx = box[n]
                u, v = uv[n]
                p = [[u, v], [u, v - 0.45 * bx[5]], [bx[0], bx[1]], [bx[2], bx[1]], [bx[0], bx[3]], [bx[2], bx[3]]]
                lab = [1, 1, 0, 0, 0, 0]
                other = [m for m in who if m != n]
                p.append(list(uv[other[0]]) if other else [u, v])
                lab.append(0 if other else 1)
                P.append(np.clip(np.array(p) - off, 0, lim).tolist())
                L.append(lab)
            r = sam(crop, points=P, labels=L, device="mps", verbose=False, imgsz=a.imgsz)[0]
            m0 = r.masks.data.cpu().numpy().astype(np.uint8) if r.masks is not None else np.zeros((0, 1, 1), np.uint8)
            if len(m0) != len(who):                # an empty mask was dropped: the order is unknown, retry each
                m0 = [None] * len(who)
            n_sam += 1
            for i, n in enumerate(who):
                bx = box[n]
                kk = max(3, int(bx[4] / 8)) | 1
                cnt = clean(m0[i], kk) if m0[i] is not None else None
                area = cv2.contourArea(cnt) if cnt is not None else 0.0
                if area < 0.5 * bx[4] * bx[5]:     # collapsed onto the tag: ask again with the body box
                    bb = (np.clip(np.array(bx[:4]).reshape(2, 2) - off, 0, lim)).ravel().tolist()
                    pp = np.clip(np.array([[uv[n][0], uv[n][1]], [uv[n][0], uv[n][1] - 0.45 * bx[5]]]) - off, 0, lim).tolist()
                    r2 = sam(crop, bboxes=[bb], points=[pp], labels=[[1, 1]], device="mps", verbose=False, imgsz=a.imgsz)[0]
                    m2 = r2.masks.data.cpu().numpy().astype(np.uint8) if r2.masks is not None else []
                    cnt = clean(m2[0], kk) if len(m2) else None
                    area = cv2.contourArea(cnt) if cnt is not None else 0.0
                    n_fallback += 1
                if cnt is None or not (0.4 * bx[4] * bx[5] <= area <= 3.5 * bx[4] * bx[5]):
                    continue
                hull = cv2.convexHull(cnt)
                if area / max(1.0, cv2.contourArea(hull)) < 0.80:   # ragged: it has leaked into the background
                    continue
                cnt = (cnt.reshape(-1, 2) + off).astype(np.int32)
                masks[n] = cnt
                last[n] = (k, uv[n].copy(), cnt)
        else:
            for n in who:                          # in-between frame: carry the mask with the tag
                if n in last and k - last[n][0] < a.every:
                    masks[n] = (last[n][2] + np.round(uv[n] - last[n][1]).astype(np.int32)).astype(np.int32)
        frames.append({"tags": tags, "poses": poses, "centres": {n: centres[n].astype(np.float32) for n in centres},
                       "uv": uv, "masks": masks})
        if k % 20 == 0 or k == N - 1:
            el = time.time() - t0
            eta = el / (k + 1) * (N - k - 1)
            bar = "#" * int(30 * (k + 1) / N)
            prog.write(f"[{bar:<30}] {100 * (k + 1) / N:5.1f}%  frame {k + 1}/{N}  elapsed {el / 60:4.1f} min  "
                       f"left {eta / 60:4.1f} min  sam calls {n_sam} (+{n_fallback} retries)\n")
            prog.flush()
    pickle.dump({"W": W, "H": H, "f": f, "names": names, "frames": frames, "t2r": dict(tr.t2r)}, open(ROOT / a.out, "wb"))
    prog.write(f"done: {len(frames)} frames, {sum(bool(fr['masks']) for fr in frames)} with a mask\n")
    prog.close()


if __name__ == "__main__":
    main()
