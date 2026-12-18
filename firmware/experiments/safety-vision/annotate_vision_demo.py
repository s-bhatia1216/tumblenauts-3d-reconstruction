"""Stage 2 of the annotated bench-demo video: captions, shaded robots, real time.

Reads the raw demo footage, the stage-1 segmentation (annotate_vision_demo_seg.py),
and the live run's event log, and writes a 30 fps video at true speed with
  - each recognised robot shaded (SAM 2.1 mask seeded from its tags),
  - the measured centre distance and the loop's state,
  - a caption band saying what is happening and what to look and listen for,
  - an end card with the results and limits.
Frame times are recovered by matching the re-tracked distances to the logged
10 Hz ticks, so the captions and the optional sound track line up with the picture.
"""
import argparse, json, pickle, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VW, VH, TOP, BAND = 1280, 720, 56, 272
OW, OH = VW, TOP + VH + BAND
FPS = 30
TINT = {0: (80, 225, 255), 1: (255, 225, 80)}      # BGR: first robot yellow, second cyan
STATE_COL = {"SAFE": (90, 205, 90), "NEAR": (40, 150, 255), "EVADE": (60, 60, 240), "NO PAIR": (165, 165, 165)}
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


F_HEAD, F_BODY, F_SMALL, F_TOP, F_TOPS, F_TINY = font(27, True), font(20), font(16), font(26, True), font(18), font(14)


def rgb(bgr):
    return (bgr[2], bgr[1], bgr[0])


def wrap(draw, text, fnt, width):
    out, line = [], ""
    for w in text.split():
        t = (line + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width:
            line = t
        else:
            out.append(line)
            line = w
    return out + [line] if line else out


# What the team should look and listen for at each trigger. Times, distances and command signs are read
# from the run log; these sentences add what the log cannot know (who was held, why a trigger was late).
NOTES = {
    1: "Trigger on threshold. Alpine's strings are held in the hand, so it turns little: you mostly hear it. "
       "Watch Baja, free on the ceiling string. Listen: flywheels first (about 1.2 s whine), then the fans.",
    2: "Late trigger: the measured distance sat at 15 to 16 cm, then jumped to 10.4 cm in one step (tag-pose "
       "noise from the moving camera). Alpine is held by its strings again. Watch Baja slew, the other way vs #1.",
    3: "Trigger on threshold. Same setup: Alpine held by its strings, Baja free. Watch Baja turn; listen for "
       "the flywheel whine, then the fan.",
    4: "Slightly early (15.0 cm): the pair closes at 3.4 cm/s and the loop looks 0.3 s ahead. Now Baja is in "
       "the hand and Alpine hangs free: watch Alpine turn. No sound was recorded for this part.",
    5: "The pair was out of view and came back already at 12.1 cm, so the trigger is late. Baja is gripped in "
       "the hand and cannot turn. Watch Alpine slew: its gyro reported 106 deg for 90 deg commanded "
       "(Baja's gyro: 1.6 deg).",
}
INTRO = ("Vision-based safety gate, bench demo",
         "One phone camera watches two robots. A robot is shaded once its AprilTags are read. The line is the "
         "distance between robot centres from the tag poses. When that distance reaches the trigger, the laptop "
         "commands both robots to evade: flywheel slew, then a fan burn.")
STATE_TEXT = {
    "SAFE": ("Both robots tracked, gate open for both",
             "The laptop sends the gate word 10 times a second through the radio base. Each robot may run its "
             "motors only while its own bit keeps arriving."),
    "NEAR": ("Closing in: within 5 cm of the trigger",
             "Nothing is commanded yet. The trigger is the 11 cm failure distance plus a 3 cm bench margin, "
             "tested on the distance predicted 0.3 s ahead."),
    "NO PAIR": ("A robot's tags are out of view",
                "The loop drops that robot's gate bit. Its firmware coasts the motors when no fresh gate has "
                "arrived for 0.6 s. No distance is measured until both robots are read again."),
    "EVADE": ("Inside the trigger distance",
              "The pair is still closer than the trigger. A new evade is only commanded after the 4 s cooldown."),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = "realtime/out/vision_demo/"
    ap.add_argument("--raw", default=d + "demo_alpine_baja_raw.mp4")
    ap.add_argument("--seg", default=d + "seg.pkl")
    ap.add_argument("--events", default=d + "events.jsonl")
    ap.add_argument("--runlog", default=d + "demo_run.log")
    ap.add_argument("--audio", help="clip from a second device to lay under the picture")
    ap.add_argument("--audio-offset", type=float, default=0.0, help="run time (s) at which the audio clip starts")
    ap.add_argument("--camera-note", default="one hand-held, moving phone")
    ap.add_argument("--audio-note", default="")
    ap.add_argument("--out", default=d + "demo_alpine_baja_explained.mp4")
    ap.add_argument("--progress", default=d + "annotate_progress.log")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--end-card", type=float, default=12.0)
    ap.add_argument("--cut", nargs=2, type=float, metavar=("T0", "T1"),
                    help="leave this span of run time (s) out of the video; the clock and timeline keep run time")
    ap.add_argument("--only", nargs=2, type=float, metavar=("T0", "T1"), help="render just this span (s), for checks")
    a = ap.parse_args()

    S = pickle.load(open(ROOT / a.seg, "rb"))
    F, names, f_px = S["frames"], S["names"], S["f"]
    N = len(F)
    short = [n.split(" (")[0] for n in names]
    ev = [json.loads(l) for l in open(ROOT / a.events)]
    ticks = [e for e in ev if "state" in e]
    tick_t = np.array([e["t"] for e in ticks])
    T_RUN = ev[-1]["t"]

    # evades: time, distance, closing rate and the two commanded angles, from the run log
    evades, lines = [], (ROOT / a.runlog).read_text().splitlines()
    for i, ln in enumerate(lines):
        if "-> EVADE #" in ln:
            p = ln.replace("=", " ").split()
            cmd = [float(x.split()[5]) for x in lines[i + 1:i + 3]]   # "-> REQ id EVADE w deg ..."
            evades.append({"n": int(ln.rsplit("#", 1)[1]), "t": float(p[1].rstrip("s")), "d": float(p[3]),
                           "close": float(p[6]), "deg": cmd})

    # frame -> run time. Each logged tick happened on one frame, in order. The raw recording is lossy, so the
    # re-tracked distances differ from the logged ones by a few millimetres and cannot be matched exactly:
    # a monotonic alignment (dynamic programming) finds the frame of every tick instead.
    fix, seen_at, dk, both = {}, {}, np.full(N, np.nan), np.zeros(N, bool)
    for k, fr in enumerate(F):
        for n, p in fr["centres"].items():
            fix[n], seen_at[n] = p.astype(float), k
        if all(n in fix for n in names):
            dk[k] = np.linalg.norm(fix[names[0]] - fix[names[1]])
            both[k] = all(k - seen_at[n] <= 3 for n in names)
    M = len(ticks)
    td = np.array([np.nan if e["d_m"] is None else e["d_m"] for e in ticks])
    INF = 1e9
    cost = np.full(N, INF)
    back = np.zeros((M, N), np.int8)
    def local(i):
        if np.isnan(td[i]):
            return np.where(both, 2.0, 0.0)
        c = np.minimum(np.abs(dk - td[i]), 0.03) / 0.003
        return np.where(np.isfinite(dk), c, 10.0)
    cost[:40] = local(0)[:40]
    for i in range(1, M):
        dt = tick_t[i] - tick_t[i - 1]
        lo, hi = max(1, int(np.floor(3 * dt))), min(120, int(np.ceil(36 * dt)) + 1)
        best, arg = np.full(N, INF), np.zeros(N, np.int8)
        for sft in range(lo, hi + 1):
            cand = np.concatenate([np.full(sft, INF), cost[:-sft]])
            m = cand < best
            best[m], arg[m] = cand[m], sft
        back[i] = arg
        cost = best + local(i)
    kf = np.zeros(M, int)
    kf[-1] = int(np.argmin(cost))
    for i in range(M - 1, 0, -1):
        kf[i - 1] = kf[i] - back[i][kf[i]]
    res = np.abs(dk[kf] - td)
    ak = np.concatenate([[0], kf, [N - 1]]) if kf[0] > 0 else np.concatenate([kf, [N - 1]])
    at = np.concatenate([[0.0], tick_t, [T_RUN]]) if kf[0] > 0 else np.concatenate([tick_t, [T_RUN]])
    keep = np.concatenate([[True], np.diff(ak) > 0])
    t_of = np.interp(np.arange(N), ak[keep], at[keep])
    print(f"time alignment: {M} ticks placed, median distance residual {1000 * np.nanmedian(res):.1f} mm, "
          f"90th percentile {1000 * np.nanpercentile(res, 90):.1f} mm", flush=True)
    for e in evades:
        e["frame"] = int(np.searchsorted(t_of, e["t"]))
    print("evade frames:", [e["frame"] for e in evades], flush=True)

    # masks: cut thin protrusions (strings, hooks), then replace masks whose area is not robot-sized (a leak
    # into the background, or half a robot) with the nearest sound mask, moved with the tag
    Dm, Hm = 0.0902, 0.111
    for n in names:
        ks = [k for k in range(N) if n in F[k]["masks"]]
        area = {}
        for k in ks:
            c = F[k]["masks"][n].reshape(-1, 2)
            z = float(F[k]["centres"][n][2])
            dpx = f_px * Dm / z
            x, y, w, h = cv2.boundingRect(c)
            m = np.zeros((h + 4, w + 4), np.uint8)
            cv2.drawContours(m, [(c - [x - 2, y - 2]).astype(np.int32)], -1, 1, -1)
            kk = max(3, int(0.28 * dpx)) | 1
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                del F[k]["masks"][n]
                continue
            c2 = max(cs, key=cv2.contourArea).reshape(-1, 2) + [x - 2, y - 2]
            F[k]["masks"][n] = c2.astype(np.int32)
            area[k] = cv2.contourArea(c2.astype(np.int32)) / (dpx * f_px * Hm / z)
        ks = sorted(area)
        arr = np.array([area[k] for k in ks])
        med = np.median(arr)                        # this robot's usual silhouette, in units of the nominal body
        good = {k: 0.8 * med <= v <= 1.25 * med for k, v in zip(ks, arr)}
        gk = np.array([k for k in ks if good[k]])
        src = {k: F[k]["masks"][n].copy() for k in gk}
        n_fix = 0
        for k in range(N):
            if n not in F[k]["uv"] or good.get(k):
                continue
            j = int(gk[np.argmin(np.abs(gk - k))]) if len(gk) else None
            if j is not None and abs(j - k) <= 8:   # borrow the nearest sound mask, moved and scaled with the tag
                g = float(F[j]["centres"][n][2]) / float(F[k]["centres"][n][2])
                F[k]["masks"][n] = np.round((src[j] - F[j]["uv"][n]) * g + F[k]["uv"][n]).astype(np.int32)
                n_fix += 1
            else:
                F[k]["masks"].pop(n, None)
        seen = sum(n in fr["uv"] for fr in F)
        print(f"{n}: tags read in {seen} frames; {len(gk)} sound masks, {n_fix} borrowed from a neighbour, "
              f"{seen - len(gk) - n_fix} left unshaded", flush=True)

    # turn of each robot after a trigger, from the pose of one of its tags (camera frame). The planar pose
    # of a small tag can flip between two solutions, so samples that jump are ignored.
    def rot(rv):
        return cv2.Rodrigues(np.asarray(rv, float))[0]
    for e in evades:
        k0 = e["frame"]
        k1 = int(np.searchsorted(t_of, e["t"] + 6.0))
        e["turn"] = {}
        for i, n in enumerate(names):
            best = None
            for key in {q for k in range(max(0, k0 - 3), min(N, k0 + 4)) for q in F[k]["poses"] if S["t2r"][q] == n}:
                R0, lastv, ser = None, 0.0, {}
                for k in range(max(0, k0 - 3), min(N, k1)):
                    if key not in F[k]["poses"]:
                        continue
                    Rk = rot(F[k]["poses"][key][0])
                    if R0 is None:
                        R0 = Rk
                    v = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ Rk) - 1) / 2, -1, 1))))
                    if abs(v - lastv) <= 25:
                        ser[k], lastv = v, v
                if best is None or len(ser) > len(best):
                    best = ser
            e["turn"][i] = best or {}
        print(f"evade #{e['n']}: largest tag turn " + ", ".join(
            f"{short[i]} {max(e['turn'][i].values(), default=float('nan')):.0f} deg ({len(e['turn'][i])} samples)"
            for i in range(2)), flush=True)

    def turn_now(e, i, k):
        """(largest turn so far, tag still in view) for robot i at frame k"""
        ser = e["turn"][i]
        past = [v for kk, v in ser.items() if kk <= k]
        return (max(past) if past else None), any(kk >= k for kk in ser)

    cap = cv2.VideoCapture(str(ROOT / a.raw))
    W, H = int(cap.get(3)), int(cap.get(4))
    sc = VW / W
    t_first, t_last = a.only if a.only else (0.0, T_RUN + a.end_card)
    cut = tuple(a.cut) if a.cut and not a.only else None
    times = [t_first + j / FPS for j in range(int(round((t_last - t_first) * FPS)))]
    if cut:
        times = [t for t in times if not cut[0] <= t < cut[1]]
    n_out = len(times)

    cmd = [a.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-"]
    if a.audio:
        delay = int(1000 * max(0.0, a.audio_offset - t_first))
        chain = f"[1:a:0]adelay={delay}|{delay},apad"
        if cut:                                     # drop the same span from the sound
            chain += (f",asplit[p][q];[p]atrim=end={cut[0]:.3f},asetpts=PTS-STARTPTS[x];"
                      f"[q]atrim=start={cut[1]:.3f},asetpts=PTS-STARTPTS[y];[x][y]concat=n=2:v=0:a=1")
        cmd += ["-ss", f"{max(0.0, t_first - a.audio_offset):.3f}", "-i", a.audio, "-filter_complex",
                chain + "[a]", "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "160k"]
    cmd += ["-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-shortest",
            "-movflags", "+faststart", str(ROOT / a.out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    prog = open(ROOT / a.progress, "a")
    a_dur = 0.0
    if a.audio:
        a_dur = float(subprocess.run([a.ffmpeg.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries",
                                      "format=duration", "-of", "csv=p=0", a.audio], capture_output=True,
                                     text=True).stdout.strip() or 0)

    def caption(t, tick):
        """(headline, body, colour, evade or None)"""
        for e in evades:
            if e["t"] <= t < e["t"] + 6.0:
                head = (f"EVADE #{e['n']}: triggered at {e['d']:.1f} cm   "
                        f"{short[0]} {e['deg'][0]:+.0f} deg, {short[1]} {e['deg'][1]:+.0f} deg")
                return head, NOTES.get(e["n"], ""), STATE_COL["EVADE"], e
        if t < 14.0:
            return INTRO[0], INTRO[1], (235, 235, 235), None
        if cut and cut[1] <= t < cut[1] + 5.0:
            def mmss(x):
                return f"{int(x // 60)}:{int(x % 60):02d}"
            return (f"{cut[1] - cut[0]:.0f} seconds removed here ({mmss(cut[0])} to {mmss(cut[1])})",
                    "Neither robot was in view for that stretch: no tags read, both gates closed, nothing commanded. "
                    "The clock and the timeline keep the run's own time.", (235, 235, 235), None)
        st = tick["state"]
        return STATE_TEXT[st][0], STATE_TEXT[st][1], STATE_COL[st], None

    def band_image(t, tick, n_done):
        img = Image.new("RGB", (OW, BAND), (17, 17, 20))
        dr = ImageDraw.Draw(img)
        head, body, col, e = caption(t, tick)
        dr.text((22, 10), head, font=F_HEAD, fill=rgb(col))
        y = 48
        for ln in wrap(dr, body, F_BODY, 836)[:4]:
            dr.text((22, y), ln, font=F_BODY, fill=(228, 228, 228))
            y += 26
        if e is not None:                           # commanded schedule of the maneuver
            te = t - e["t"]
            x0, x1, yb = 22, 858, 132
            segs = [(0.0, 1.2, "SLEW: flywheel 1.2 s", (40, 150, 255)), (1.2, 2.0, "BURN: fan 0.8 s", (230, 150, 60)),
                    (2.0, 6.0, "cooldown until 4 s after the trigger: no new command", (70, 70, 76))]
            for s0, s1, lab, c in segs:
                xa, xb = x0 + (x1 - x0) * s0 / 6.0, x0 + (x1 - x0) * s1 / 6.0
                on = s0 <= te < s1
                dr.rectangle([xa, yb, xb - 2, yb + 22], fill=rgb(c) if on else (44, 44, 50))
                if dr.textlength(lab, font=F_TINY) < xb - xa - 8:
                    dr.text((xa + 5, yb + 3), lab, font=F_TINY, fill=(255, 255, 255) if on else (150, 150, 150))
            xm = x0 + (x1 - x0) * min(te, 6.0) / 6.0
            dr.rectangle([xm - 1, yb - 4, xm + 1, yb + 26], fill=(255, 255, 255))
            parts = []
            for i in range(2):
                v, vis = turn_now(e, i, k_now[0])
                parts.append(f"{short[i]} " + ("no reading" if v is None else f"{v:.0f} deg" + ("" if vis else "+ (tag turned out of view)")))
            dr.text((22, yb + 30), "Turn since the trigger, from one tag's pose (approximate, camera is moving):  " + "    ".join(parts), font=F_SMALL,
                    fill=(255, 255, 255))
        # right column: per-robot gate, sound
        mask = int(tick["mask"], 16)
        for i, n in enumerate(short):
            y0 = 12 + 46 * i
            seen = bool(mask & gate_bits[i])
            dr.ellipse([884, y0 + 4, 902, y0 + 22], fill=rgb(TINT[i]))
            dr.text((912, y0), n, font=font(20, True), fill=(240, 240, 240))
            dr.text((912, y0 + 22), "tags read, gate OPEN" if seen else "tags not read, gate CLOSED: motors coast",
                    font=F_SMALL, fill=(120, 220, 120) if seen else (170, 170, 170))
        if a.audio:
            on = a.audio_offset <= t < a.audio_offset + a_dur
            dr.text((884, 108), ("SOUND ON: " + a.audio_note) if on else "no sound recorded for this part",
                    font=F_SMALL, fill=(255, 215, 120) if on else (130, 130, 130))
        # timeline
        x0, x1, yt = 22, OW - 22, 214
        dr.rectangle([x0, yt, x1, yt + 8], fill=(52, 52, 58))
        if a.audio:
            dr.rectangle([x0 + (x1 - x0) * a.audio_offset / T_RUN, yt + 9,
                          x0 + (x1 - x0) * min(T_RUN, a.audio_offset + a_dur) / T_RUN, yt + 12], fill=(255, 215, 120))
        if cut:
            xa, xb = (x0 + (x1 - x0) * c / T_RUN for c in cut)
            dr.rectangle([xa, yt - 2, xb, yt + 10], fill=(17, 17, 20), outline=(120, 120, 126))
            lab = f"{cut[1] - cut[0]:.0f} s cut"
            dr.text(((xa + xb) / 2 - dr.textlength(lab, font=F_TINY) / 2, yt - 21), lab, font=F_TINY, fill=(150, 150, 156))
        for e2 in evades:
            xe = x0 + (x1 - x0) * e2["t"] / T_RUN
            dr.rectangle([xe - 2, yt - 5, xe + 2, yt + 13], fill=rgb(STATE_COL["EVADE"]))
            dr.text((xe - 4, yt - 23), str(e2["n"]), font=F_TINY, fill=(235, 235, 235))
        xp = x0 + (x1 - x0) * min(t, T_RUN) / T_RUN
        dr.polygon([(xp - 6, yt - 9), (xp + 6, yt - 9), (xp, yt + 1)], fill=(255, 255, 255))
        dr.text((22, BAND - 40), "Camera: " + a.camera_note, font=F_TINY, fill=(150, 150, 156))
        foot = "  |  ".join(x for x in (("Sound: " + a.audio_note) if a.audio_note else "",
                                         "Shading: SAM 2.1 mask seeded from the robot's own tags",
                                         "Motor phases shown are the commanded schedule") if x)
        dr.text((22, BAND - 21), foot, font=F_TINY, fill=(150, 150, 156))
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def top_image(t, tick, n_done):
        img = Image.new("RGB", (OW, TOP), (17, 17, 20))
        dr = ImageDraw.Draw(img)
        st = tick["state"]
        txt = st if tick["d_m"] is None else f"{st}   d = {100 * tick['d_m']:.1f} cm"
        dr.text((22, 12), txt, font=F_TOP, fill=rgb(STATE_COL[st]))
        dr.text((470, 18), "trigger 14.0 cm  =  d_min 11.0 + 3.0 margin", font=F_TOPS, fill=(200, 200, 200))
        r = f"{int(t // 60)}:{t % 60:04.1f}   evades {n_done}/{len(evades)}"
        dr.text((OW - 22 - dr.textlength(r, font=F_TOPS), 18), r, font=F_TOPS, fill=(200, 200, 200))
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    k_now = [0]
    gate_bits = [1 << 1, 1 << 7]                    # wire bits of the pair's radio ids (2 and 8)

    def label(img, text, org, col):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        x, y = int(org[0] - tw / 2), int(org[1])
        cv2.rectangle(img, (x - 6, y - th - 7), (x + tw + 6, y + 6), (20, 20, 24), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)

    def picture(frame, fr, t, tick):
        img = cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA)
        over = img.copy()
        cnts = {}
        for i, n in enumerate(names):
            if n in fr["masks"]:
                cnts[i] = np.round(fr["masks"][n] * sc).astype(np.int32).reshape(-1, 1, 2)
                cv2.drawContours(over, [cnts[i]], -1, TINT[i], -1)
        img = cv2.addWeighted(over, 0.42, img, 0.58, 0)
        for i, c in cnts.items():
            cv2.drawContours(img, [c], -1, TINT[i], 2, cv2.LINE_AA)
        for key, c in fr["tags"].items():
            cv2.polylines(img, [np.round(c * sc).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
        st = tick["state"]
        pts = {i: (fr["uv"][n] * sc) for i, n in enumerate(names) if n in fr["uv"]}
        if len(pts) == 2 and tick["d_m"] is not None:
            p0, p1 = (tuple(int(v) for v in pts[i]) for i in (0, 1))
            cv2.line(img, p0, p1, STATE_COL[st], 3, cv2.LINE_AA)
            mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 - 10)
            label(img, f"{100 * tick['d_m']:.1f} cm", mid, STATE_COL[st])
        e = next((e for e in evades if e["t"] <= t < e["t"] + 2.0), None)
        for i, p in pts.items():
            txt = short[i]
            if e is not None:
                txt += "  FLYWHEEL" if t - e["t"] < 1.2 else "  FAN"
            top = cnts[i].reshape(-1, 2)[:, 1].min() if i in cnts else p[1] - 40
            x = cnts[i].reshape(-1, 2)[:, 0].mean() if i in cnts else p[0]
            label(img, txt, (x, max(24, top - 10)), TINT[i])
        return img

    def end_card(last):
        base = np.full_like(last, (20, 17, 17))
        base[TOP:TOP + VH] = (cv2.GaussianBlur(last[TOP:TOP + VH], (0, 0), 9) * 0.2).astype(np.uint8)
        img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(img)
        dr.text((60, 40), "What this run showed", font=font(38, True), fill=(245, 245, 245))
        ds = ", ".join(f"{e['d']:.1f}" for e in evades)
        seen = sum(tk["d_m"] is not None for tk in ticks) / max(1, len(ticks))
        dmin = min(tk["d_m"] for tk in ticks if tk["d_m"] is not None)
        items = [
            f"{len(evades)} vision-triggered evades in {T_RUN / 60:.0f} minutes, at {ds} cm (trigger 14.0 cm).",
            "Chain exercised end to end: phone camera, AprilTag pose, centre distance, 10 Hz gate over the radio, "
            "robot flywheel and fan.",
            "A robot the camera cannot read has its gate closed, and its firmware coasts the motors after 0.6 s.",
            "Largest turn seen after each trigger, from one tag's pose (approximate; a lower bound once the tag turns away): "
            + "; ".join(f"#{e['n']} " + ", ".join(
                f"{short[i]} {max(e['turn'][i].values()):.0f}" for i in range(2) if e["turn"][i]) for e in evades)
            + " deg. The robot held by hand or by its strings turns little; the free one slews.",
            "Robot gyro, evade #5: Alpine (free on its string) turned 106 deg for 90 deg commanded; "
            "Baja (held in the hand) 1.6 deg. Gyro results of the earlier evades were not read back.",
            f"Limits: one hand-held, uncalibrated camera, so centimetres are approximate and both robots were read "
            f"only {100 * seen:.0f} % of the time. Strings and hands resist the turn. The smallest measured distance "
            f"was {100 * dmin:.1f} cm: this shows detection and reaction, not prevention.",
            "Flight would use fixed, calibrated cameras and the full safety filter, which acts much earlier than "
            "this single bench threshold.",
            "Firmware: safety-filtering branch on base and robots, motor PWM at or below 200.",
        ]
        y = 108
        for it in items:
            dr.ellipse([64, y + 9, 74, y + 19], fill=(255, 215, 120))
            for ln in wrap(dr, it, font(22), OW - 160):
                dr.text((92, y), ln, font=font(22), fill=(232, 232, 232))
                y += 30
            y += 13
        dr.text((60, OH - 50), "Camera: " + a.camera_note + (("   |   Sound: " + a.audio_note) if a.audio_note else ""), font=F_SMALL,
                fill=(160, 160, 166))
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    k, frame = -1, None
    canvas = np.zeros((OH, OW, 3), np.uint8)
    last_key, t0w = None, time.time()
    for j, t in enumerate(times):
        if t >= T_RUN:
            if last_key != "end":
                canvas = end_card(canvas)
                last_key = "end"
            ff.stdin.write(canvas.tobytes())
            continue
        moved = False
        while k + 1 < N and (k < 0 or t_of[k + 1] <= t):
            ok, fr_img = cap.read()
            if not ok:
                break
            frame, k, moved = fr_img, k + 1, True
        tick = ticks[max(0, int(np.searchsorted(tick_t, t, side="right")) - 1)]
        n_done = sum(e["t"] <= t for e in evades)
        k_now[0] = k
        if moved or j == 0:
            canvas[TOP:TOP + VH] = picture(frame, F[k], t, tick)
        key = (round(t, 1), tick["t"])
        if key != last_key:
            canvas[:TOP] = top_image(t, tick, n_done)
            canvas[TOP + VH:] = band_image(t, tick, n_done)
            last_key = key
        ff.stdin.write(canvas.tobytes())
        if j % 150 == 0 or j == n_out - 1:
            el = time.time() - t0w
            bar = "#" * int(30 * (j + 1) / n_out)
            prog.write(f"render [{bar:<30}] {100 * (j + 1) / n_out:5.1f}%  elapsed {el / 60:4.1f} min  "
                       f"left {el / (j + 1) * (n_out - j - 1) / 60:4.1f} min\n")
            prog.flush()
    ff.stdin.close()
    ff.wait()
    prog.write(f"render done: {a.out}\n")
    print("wrote", a.out, "ffmpeg exit", ff.returncode)


if __name__ == "__main__":
    main()
