"""Build the real-frame showcase assets for docs/index.html (Section 3).

Inputs are the *measured* prediction streams kept under
``benchmarks/_work/pred/5070ti_neo_rife_live_action/`` and
``benchmarks/_work/pred/5070ti_torch_fp16_live_action/`` plus the odd-frame GT
stream.  Nothing here is synthetic: every image is frame 229 (the motion peak of
the 15 s slice = source 60 fps frame 459) of the actual prediction.

Outputs (docs/assets/):
  live_action_gt.jpg           1280x720  ground-truth odd frame 229
  live_action_neo.jpg          1280x720  NeoRIFE 4.26 prediction for the same frame
  live_action_crop_gt.jpg      960x540   1:1 crop (x=380,y=440) of the GT
  live_action_crop_torch.jpg   960x540   PyTorch FP16 4.26 prediction (same crop)
  live_action_crop_neo.jpg     960x540   NeoRIFE 4.26 prediction (same crop)
  live_action_neo_720p60.mp4   720p60 0.82 s loop: even input frames + NeoRIFE 4.26 odd predictions
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "benchmarks" / "_work"
ASSETS = ROOT / "docs" / "assets"
GT = WORK / "gt_odd_30fps.mkv"
EVEN = WORK / "even_30fps.mkv"
NEO = WORK / "pred" / "5070ti_neo_rife_live_action" / "4.26_odd_pred.mkv"
TORCH = WORK / "pred" / "5070ti_torch_fp16_live_action" / "4.26_odd_pred.mkv"

FRAME = 229            # odd-frame index: motion peak of the 15 s slice
CROP = (380, 440, 960, 540)  # x, y, w, h in 1920x1080 (both horses' legs + tail)
LOOP_EVEN_START = 218  # even-frame indices 218..242 -> 60fps frames 436..484
LOOP_EVEN_END = 242


def _run(cmd):
    cp = subprocess.run(cmd, capture_output=True)
    if cp.returncode != 0:
        raise RuntimeError(cp.stderr.decode("utf-8", "replace")[-800:])


def extract_jpeg(src: Path, n: int, out: Path, scale=None, crop=None, q=2):
    vf = f"select='eq(n\\,{n})'"
    if crop:
        x, y, w, h = crop
        vf += f",crop={w}:{h}:{x}:{y}"
    if scale:
        vf += f",scale={scale[0]}:{scale[1]}:flags=lanczos"
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
          "-vf", vf, "-frames:v", "1", "-q:v", str(q), str(out)])


def read_range(src: Path, start: int, end: int, w=1920, h=1080) -> np.ndarray:
    """Decode inclusive frame range via select, return HWC uint8 RGB array."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(src),
           "-vf", f"select='between(n\\,{start}\\,{end})'", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    cp = subprocess.run(cmd, capture_output=True)
    if cp.returncode != 0:
        raise RuntimeError(cp.stderr.decode("utf-8", "replace")[-800:])
    arr = np.frombuffer(cp.stdout, dtype=np.uint8)
    n = len(arr) // (w * h * 3)
    a = arr[: n * w * h * 3].reshape(n, h, w, 3)
    print(f"  read {src.name} frames {start}..{end}: {n} frames")
    return a


def build_loop(out: Path, crf=24):
    ev = read_range(EVEN, LOOP_EVEN_START, LOOP_EVEN_END)   # 25 frames
    od = read_range(NEO, LOOP_EVEN_START, LOOP_EVEN_END - 1)  # 24 frames
    if len(ev) != 25 or len(od) != 24:
        raise RuntimeError(f"unexpected loop frame counts: even={len(ev)} odd={len(od)}")
    frames = []
    for i in range(len(od)):
        frames.append(ev[i])
        frames.append(od[i])
    frames.append(ev[-1])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "60", "-i", "-",
           "-vf", "scale=1280:720:flags=lanczos", "-an", "-c:v", "libx264",
           "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-g", "30", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()
    except Exception:
        p.kill()
        raise
    err = p.stderr.read().decode("utf-8", "replace")
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(err[-800:])
    print(f"  loop: {len(frames)} frames @60fps -> {out.name} {out.stat().st_size/1e6:.2f} MB")


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for p in (GT, EVEN, NEO, TORCH):
        if not p.is_file():
            print("MISSING:", p)
            return 1

    print("full frames (1280x720):")
    extract_jpeg(GT, FRAME, ASSETS / "live_action_gt.jpg", scale=(1280, 720), q=2)
    extract_jpeg(NEO, FRAME, ASSETS / "live_action_neo.jpg", scale=(1280, 720), q=2)

    print("640x360 crops:")
    for src, name in ((GT, "live_action_crop_gt.jpg"), (TORCH, "live_action_crop_torch.jpg"), (NEO, "live_action_crop_neo.jpg")):
        extract_jpeg(src, FRAME, ASSETS / name, crop=CROP, q=2)

    print("60fps loop:")
    build_loop(ASSETS / "live_action_neo_720p60.mp4", crf=24)

    manifest = {
        "source": "IMG_3232.MOV last 15 s (frames 1377..2276 of the source)",
        "frame_index_30fps_odd": FRAME,
        "source_60fps_frame": 2 * FRAME + 1,
        "crop_xywh": list(CROP),
        "loop": {"even_start": LOOP_EVEN_START, "even_end": LOOP_EVEN_END,
                 "frames": 49, "fps": 60, "size": "1280x720",
                 "codec": "H.264 CRF 24", "src": "even inputs + NeoRIFE 4.26 pred odd frames"},
        "models": {"neo_rife": "4.26 (rife426.pth)", "torch_fp16": "4.26 (rife426.pth)"},
    }
    (ASSETS / "showcase_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in sorted(ASSETS.glob("live_action_*")):
        print(f"{f.name:34s} {f.stat().st_size:10d} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
