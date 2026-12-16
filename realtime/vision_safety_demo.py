"""Bench demo: camera -> AprilTags -> pair distance -> robots act (via the dashboard).

Two tagged robots in front of one camera. Each control period (10 Hz):

  * every robot with a fresh tag fix gets its bit in "SAFETY <maskhex>", so a
    robot the camera loses is vetoed by the base's SGATE relay, and a dead
    script is the robots' 600 ms deadman (firmware: safety-filtering branch);
  * when the predicted centre distance d + min(d_dot, 0) * lookahead falls to
    d_min + margin (d_min = 0.110 m, the failure distance of the flight
    filters), both robots get "REQ <id> EVADE <w> <deg> <burn_ms> <wpwm> <tpwm>":
    flywheel slew, stop, thruster burn. On a desk the body cannot turn, so the
    slew runs to its timeout; the point is the audible/visible response.

This is a BENCH BARRIER (one distance threshold, bench-sized margin), not the
flight filter: Filter E with the flight bounds would trigger near 0.9 m. The
flywheel -> body-axis mapping is unmeasured (docs/firmware_week.md), so the
slew direction is nominal.

Commands go through the running dashboard (POST /api/send), which owns the
base's serial port; --dry-run prints them instead. The overlay marks each
robot with its projected body disc (model-based, from the tag pose; not a
learned segmentation).

    python realtime/vision_safety_demo.py --camera 0 --show
    python realtime/vision_safety_demo.py --video <clip> --robots robots.json \
        --rig rigs/2026-10-15_arena.json --pair "Robot A (tags 0-2)=101" "Robot B (tags 3-5)=102" --dry-run
"""
import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "realtime"))
from fast_tracker import FastTagTracker  # noqa: E402
from safety_link import encode_evade, encode_safety, wire_bit  # noqa: E402

PWM_CAP = 200          # bench rule: never above 200
FRESH_S = 0.5          # a fix older than this closes that robot's gate


class Sink:
    def __init__(self, url, dry):
        self.url, self.dry, self.sent, self.fail = url, dry, 0, 0

    def send(self, line, quiet=False):
        line = line.strip()
        self.sent += 1
        if self.dry:
            if not quiet:
                print("  -> " + line, flush=True)
            return True
        try:
            req = urllib.request.Request(self.url + "/api/send", data=json.dumps({"command": line}).encode(),
                                         headers={"Content-Type": "application/json"})
            ok = json.load(urllib.request.urlopen(req, timeout=1.0)).get("ok", False)
        except Exception:
            ok = False
        self.fail += not ok
        if not quiet:
            print(("  -> " if ok else "  !! NOT SENT ") + line, flush=True)
        return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int)
    src.add_argument("--video")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--robots", default="robots_zerog.json")
    ap.add_argument("--rig", default="rigs/vej02_robot_geometry.json", help="tag sizes (flight fleet 25.8 / 42.8 mm)")
    ap.add_argument("--pair", nargs=2, default=["Pembroke (Z3)=3", "Wakanda (Z4)=4"], metavar="NAME=ID")
    ap.add_argument("--focal", type=float, help="focal length in px at the capture width (default: GoPro model for "
                    "3840-wide footage, else 0.72 x width, an ASSUMED ~70 deg webcam; lateral distances do not depend on it)")
    ap.add_argument("--d-min", type=float, default=0.110)
    ap.add_argument("--margin", type=float, default=0.03, help="bench allowance on top of d_min (m)")
    ap.add_argument("--lookahead", type=float, default=0.3, help="s of closing motion anticipated")
    ap.add_argument("--wheel", type=int, default=1, choices=(1, 2))
    ap.add_argument("--deg", type=float, default=90.0)
    ap.add_argument("--burn-ms", type=int, default=800)
    ap.add_argument("--wpwm", type=int, default=180)
    ap.add_argument("--tpwm", type=int, default=120)
    ap.add_argument("--slewmax", type=int, default=1200, help="EVCFG slewmax (ms): desk robots cannot turn")
    ap.add_argument("--cooldown", type=float, default=4.0, help="s before the same pair is commanded again")
    ap.add_argument("--dashboard", default="http://localhost:8000")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show", action="store_true", help="live window (q quits)")
    ap.add_argument("--record", help="write the annotated view to this mp4")
    ap.add_argument("--record-raw", help="also write the untouched camera frames to this mp4")
    ap.add_argument("--out", default="realtime/out/vision_demo")
    a = ap.parse_args()
    if max(a.wpwm, a.tpwm) > PWM_CAP:
        ap.error(f"PWM above the bench cap of {PWM_CAP}")

    names, ids = zip(*[(p.rsplit("=", 1)[0], int(p.rsplit("=", 1)[1])) for p in a.pair])
    if any(wire_bit(i) is None for i in ids):
        ap.error("id outside the SGATE mask")
    allmap = json.loads((ROOT / a.robots).read_text())
    sub = {n: allmap[n] for n in names}            # only this pair: tag16h5 false reads cannot become robots
    tmp = Path(tempfile.mkdtemp()) / "pair.json"
    tmp.write_text(json.dumps(sub))
    rig = json.loads((ROOT / a.rig).read_text())
    rig = rig.get("robots", rig)
    rigf = tmp.with_name("rig.json")
    rigf.write_text(json.dumps({"robots": rig}))

    cap = cv2.VideoCapture(a.camera, cv2.CAP_AVFOUNDATION) if a.camera is not None else cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit("cannot open the video source")
    live = a.camera is not None
    if live:                                       # a phone camera can take a few seconds to start delivering
        t_w = time.perf_counter()
        while not cap.read()[0]:
            if time.perf_counter() - t_w > 10:
                sys.exit("the camera opened but delivered no frames in 10 s")
            time.sleep(0.1)
    if not live and a.start_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * a.start_s)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tr = FastTagTracker(tmp, ROOT / "tracks/error_model.json", rigf, size=(W, H))
    if a.focal or W != 3840:
        f = a.focal or 0.72 * W
        tr.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        tr.D = np.zeros(5)
    f_px = tr.K[0, 0]
    body_r = rig["enclosure_diameter_m"] / 2

    sink = Sink(a.dashboard, a.dry_run)
    trig = a.d_min + a.margin
    print(f"{W}x{H} @ {fps:.0f} fps, f = {f_px:.0f} px{'' if a.focal or W == 3840 else ' (assumed)'}; "
          f"evade at {trig * 100:.1f} cm (d_min {a.d_min * 100:.1f} + {a.margin * 100:.1f})", flush=True)
    for i in ids:
        sink.send(f"REQ {i} DISARM")               # no IMU-triggered flight program while handled
        sink.send(f"REQ {i} EVCFG slewmax={a.slewmax} stopmax=400")
        sink.send(f"REQ {i} SAFE ON")

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "events.jsonl", "w")
    writer = None
    raw_writer = None
    fix = {}                                       # name -> (t, centre)
    d_hist = []                                    # (t, d) for the closing rate
    next_ctl, last_evade, n_evade, sign = 0.0, -1e9, 0, 1
    state, d, d_dot, mask = "NO PAIR", None, 0.0, 0
    t0 = time.perf_counter()
    k = 0
    bad = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if live and bad < 30:              # ride out a short camera hiccup; the deadman covers the gap
                    bad += 1
                    time.sleep(0.03)
                    continue
                break
            bad = 0
            now = (time.perf_counter() - t0) if live else k / fps
            k += 1
            if a.seconds and now > a.seconds:
                break
            found, centres, _ = tr.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            for r, p in centres.items():
                fix[r] = (now, p)

            if now >= next_ctl:
                next_ctl = now + 0.1
                fresh = [n for n in names if n in fix and now - fix[n][0] <= FRESH_S]
                mask = sum(1 << wire_bit(i) for n, i in zip(names, ids) if n in fresh)
                sink.send(encode_safety(mask), quiet=True)
                if len(fresh) == 2:
                    d = float(np.linalg.norm(fix[names[0]][1] - fix[names[1]][1]))
                    d_hist = [(t, x) for t, x in d_hist if now - t <= 0.6] + [(now, d)]
                    d_dot = 0.0
                    if len(d_hist) >= 4 and d_hist[-1][0] - d_hist[0][0] >= 0.25:
                        tt, dd = np.array(d_hist).T
                        d_dot = float(np.polyfit(tt - tt.mean(), dd, 1)[0])
                    d_pred = d + min(d_dot, 0.0) * a.lookahead
                    if d_pred <= trig:
                        state = "EVADE"
                        if now - last_evade >= a.cooldown:
                            last_evade, n_evade = now, n_evade + 1
                            print(f"t={now:6.2f}s  d={d * 100:5.1f} cm  closing {-d_dot * 100:4.1f} cm/s  -> EVADE #{n_evade}",
                                  flush=True)
                            for i, s in zip(ids, (sign, -sign)):
                                sink.send(encode_evade(i, a.wheel, s * a.deg, a.burn_ms, a.wpwm, a.tpwm))
                            sign = -sign           # alternate so repeated triggers reverse the wheels
                            log.write(json.dumps({"t": round(now, 2), "event": "evade", "d_m": round(d, 4),
                                                  "d_dot": round(d_dot, 4)}) + "\n")
                    else:
                        state = "NEAR" if d_pred <= trig + 0.05 else "SAFE"
                else:
                    state, d, d_hist = "NO PAIR", None, []
                log.write(json.dumps({"t": round(now, 2), "mask": f"{mask:X}", "state": state,
                                      "d_m": None if d is None else round(d, 4)}) + "\n")

            if a.record_raw:
                if raw_writer is None:
                    raw_writer = cv2.VideoWriter(a.record_raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
                raw_writer.write(frame)
            if a.show or a.record:
                col = {"SAFE": (80, 200, 80), "NEAR": (0, 190, 255), "EVADE": (50, 50, 235), "NO PAIR": (160, 160, 160)}[state]
                over = frame.copy()
                pts = {}
                for n in names:
                    if n in fix and now - fix[n][0] <= FRESH_S:
                        p = fix[n][1]
                        uv = cv2.projectPoints(p.reshape(1, 3), np.zeros(3), np.zeros(3), tr.K, tr.D)[0].ravel()
                        r_px = int(f_px * body_r / max(p[2], 1e-3))
                        pts[n] = (int(uv[0]), int(uv[1]))
                        cv2.circle(over, pts[n], r_px, col, -1)
                        cv2.circle(frame, pts[n], r_px, col, max(2, W // 640))
                frame = cv2.addWeighted(over, 0.35, frame, 0.65, 0)
                for c in found.values():
                    cv2.polylines(frame, [c.astype(np.int32)], True, (255, 255, 0), max(2, W // 960))
                sc = W / 1280
                for n, q in pts.items():
                    cv2.putText(frame, n.split(" (")[0], (q[0] - 40, q[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * sc,
                                (255, 255, 255), max(2, int(2 * sc)), cv2.LINE_AA)
                if len(pts) == 2:
                    cv2.line(frame, pts[names[0]], pts[names[1]], col, max(2, int(3 * sc)))
                txt = (f"{state}   d = {d * 100:.1f} cm   trigger {trig * 100:.1f} cm   d_min {a.d_min * 100:.1f} cm"
                       if d is not None else "NO PAIR: need both robots' tags in view (gates closed for unseen robots)")
                cv2.rectangle(frame, (0, 0), (W, int(60 * sc)), (25, 25, 25), -1)
                cv2.putText(frame, txt, (int(12 * sc), int(40 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, col,
                            max(2, int(2 * sc)), cv2.LINE_AA)
                cv2.putText(frame, f"gate mask {mask:X}   evades {n_evade}", (int(12 * sc), H - int(16 * sc)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7 * sc, (235, 235, 235), max(1, int(2 * sc)), cv2.LINE_AA)
                view = cv2.resize(frame, (1280, int(1280 * H / W)))
                if a.record:
                    if writer is None:
                        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), fps, view.shape[1::-1])
                    writer.write(view)
                if a.show:
                    cv2.imshow("vision safety demo (q quits)", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        sink.send("SAFETY OFF")                    # all-coast gate; the deadman owns the rest
        for i in ids:
            sink.send(f"REQ {i} STOP")
            sink.send(f"REQ {i} SAFE OFF")
        cap.release()
        if writer is not None:
            writer.release()
        if raw_writer is not None:
            raw_writer.release()
        log.close()
    print(json.dumps({"frames": k, "evades": n_evade, "commands": sink.sent, "not_sent": sink.fail}))


if __name__ == "__main__":
    main()
