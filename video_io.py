"""Fast video frame reader using ffmpeg with Apple VideoToolbox hardware decode.

OpenCV's software HEVC decoder manages ~16 fps on the 4K 10-bit DJI footage;
hardware decode through ffmpeg is ~8x faster.
"""

import re
import subprocess

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def probe(path):
    """Return (width, height, fps, n_frames) for the first video stream."""
    # imageio-ffmpeg ships ffmpeg but not ffprobe, so parse `ffmpeg -i` output.
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True).stderr
    stream = next(l for l in err.splitlines() if "Video:" in l)
    w, h = map(int, re.search(r", (\d{2,5})x(\d{2,5})", stream).groups())
    fps = float(re.search(r"([\d.]+) fps", stream).group(1))
    hh, mm, ss = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    n = int(round((int(hh) * 3600 + int(mm) * 60 + float(ss)) * fps))
    return w, h, fps, n


def frames(path, color=False, hwaccel=True, start_frame=0):
    """Yield (frame_index, ndarray) for every frame; gray (H,W) or BGR (H,W,3).

    start_frame seeks first (frame-accurate) so earlier frames are not decoded.
    """
    w, h, fps, _ = probe(path)
    pix_fmt, ch = ("bgr24", 3) if color else ("gray", 1)
    cmd = [FFMPEG, "-v", "fatal"]  # "error" also reports the broken pipe when we stop early
    if hwaccel:
        cmd += ["-hwaccel", "videotoolbox"]
    if start_frame:
        cmd += ["-ss", f"{start_frame / fps:.6f}"]
    cmd += ["-i", str(path), "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    size = w * h * ch
    shape = (h, w, ch) if color else (h, w)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size * 2)
    try:
        idx = start_frame
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield idx, np.frombuffer(buf, np.uint8).reshape(shape)
            idx += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


class H264Writer:
    """Write BGR frames to a browser/GitHub-playable H.264 .mp4 via ffmpeg."""

    def __init__(self, path, fps, size, crf=23):
        w, h = size
        self.proc = subprocess.Popen(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
             "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def release(self):
        self.proc.stdin.close()
        self.proc.wait()
