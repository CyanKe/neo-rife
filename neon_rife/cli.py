"""Standalone ``neon-rife`` CLI for end-to-end GPU video frame interpolation.

Uses ``ffprobe`` + ``ffmpeg`` rawvideo RGB24 pipes for zero-PyTorch decoding and
automatic NVENC (with libx264 CPU fallback) encoding plus audio stream copy.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from . import NeonRife


def _probe_video(input_path: Path) -> tuple[int, int, Fraction, int | None, bool]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe not found on PATH. Please install FFmpeg.")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        str(input_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {input_path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = int(v_stream["width"])
    height = int(v_stream["height"])
    fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
    try:
        fps = Fraction(fps_str)
        if fps <= 0:
            fps = Fraction(30, 1)
    except (ValueError, ZeroDivisionError):
        fps = Fraction(30, 1)

    nb_frames_raw = v_stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if (nb_frames_raw and str(nb_frames_raw).isdigit()) else None
    return width, height, fps, nb_frames, has_audio


def _build_encoder_cmd(
    ffmpeg: str,
    width: int,
    height: int,
    out_fps: Fraction,
    output_path: Path,
    input_path: Path,
    *,
    has_audio: bool,
    codec: str,
    crf: int,
) -> list[str]:
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{out_fps.numerator}/{out_fps.denominator}",
        "-i",
        "pipe:0",
    ]
    if has_audio:
        cmd.extend(["-i", str(input_path), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"])
    else:
        cmd.extend(["-map", "0:v:0"])

    if codec == "h264_nvenc":
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf), "-pix_fmt", "yuv420p"])
    elif codec == "hevc_nvenc":
        cmd.extend(["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", str(crf), "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p"])

    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd


def _has_nvenc(ffmpeg: str, encoder: str) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        return encoder in proc.stdout
    except Exception:
        return False


def _run_transcode(
    input_path: Path,
    output_path: Path,
    weights_path: Path,
    *,
    multiplier: int = 2,
    scale: str = "auto",
    scene_cut: float = 0.25,
    codec: str = "auto",
    crf: int = 18,
    cache_dir: Path | None = None,
    no_cuda_graph: bool = False,
    quiet: bool = False,
) -> dict[str, float | int | str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Please install FFmpeg.")

    width, height, in_fps, nb_frames, has_audio = _probe_video(input_path)
    out_fps = in_fps * multiplier
    frame_bytes = width * height * 3

    if codec == "auto":
        chosen_codec = "h264_nvenc" if _has_nvenc(ffmpeg, "h264_nvenc") else "libx264"
    else:
        chosen_codec = codec

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with NeonRife(
        weights_path,
        scale=scale,
        cache_dir=cache_dir,
        use_cuda_graph=not no_cuda_graph,
    ) as engine:
        def _execute_with_codec(enc_codec: str) -> tuple[int, int, float]:
            dec_cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
            enc_cmd = _build_encoder_cmd(
                ffmpeg,
                width,
                height,
                out_fps,
                output_path,
                input_path,
                has_audio=has_audio,
                codec=enc_codec,
                crf=crf,
            )
            dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
            enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert dec.stdout is not None and enc.stdin is not None and enc.stderr is not None

            t0 = time.perf_counter()
            in_count = 0
            out_count = 0
            timesteps = [j / float(multiplier) for j in range(1, multiplier)]
            engine.invalidate_cache()
            prev_frame: np.ndarray | None = None

            try:
                while True:
                    raw = dec.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    cur_frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
                    in_count += 1

                    if prev_frame is not None:
                        is_cut = scene_cut > 0.0 and engine.frame_diff_l1(prev_frame, cur_frame) >= scene_cut
                        if is_cut:
                            prev_bytes = prev_frame.tobytes()
                            for _ in timesteps:
                                enc.stdin.write(prev_bytes)
                                out_count += 1
                            engine.invalidate_cache()
                        else:
                            preds = engine.interpolate_pair(
                                prev_frame,
                                cur_frame,
                                timesteps,
                                cache_keys=(in_count - 2, in_count - 1),
                            )
                            for p in (preds if isinstance(preds, list) else [preds]):
                                enc.stdin.write(p.tobytes())
                                out_count += 1

                    enc.stdin.write(raw)
                    out_count += 1
                    prev_frame = cur_frame
                    if not quiet and nb_frames and (in_count % 30 == 0 or in_count == nb_frames):
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        print(
                            f"\r[neon-rife] {in_count}/{nb_frames} in -> {out_count} out "
                            f"({out_count / elapsed:.1f} out-fps)",
                            end="",
                            flush=True,
                        )

                # Pad tail to exact `in_count * multiplier` frames so 2x/Nx duration matches 100%.
                if prev_frame is not None and multiplier > 1:
                    tail_bytes = prev_frame.tobytes()
                    for _ in range(multiplier - 1):
                        enc.stdin.write(tail_bytes)
                        out_count += 1
            finally:
                dec.stdout.close()
                try:
                    enc.stdin.close()
                except OSError:
                    pass
                dec_rc = dec.wait()
                enc_stderr = enc.stderr.read().decode("utf-8", errors="replace")
                enc_rc = enc.wait()

            if not quiet:
                print(flush=True)
            if dec_rc != 0:
                raise RuntimeError(f"ffmpeg decode failed (exit {dec_rc})")
            if enc_rc != 0:
                raise RuntimeError(f"ffmpeg encode ({enc_codec}) failed (exit {enc_rc}): {enc_stderr.strip()}")
            return in_count, out_count, time.perf_counter() - t0

        try:
            in_n, out_n, wall = _execute_with_codec(chosen_codec)
        except RuntimeError as exc:
            if codec == "auto" and chosen_codec != "libx264":
                if not quiet:
                    print(f"[neon-rife] {chosen_codec} unavailable ({exc}); falling back to libx264.", flush=True)
                chosen_codec = "libx264"
                in_n, out_n, wall = _execute_with_codec(chosen_codec)
            else:
                raise

    return {
        "input_frames": in_n,
        "output_frames": out_n,
        "width": width,
        "height": height,
        "in_fps": float(in_fps),
        "out_fps": float(out_fps),
        "wall_seconds": wall,
        "throughput_fps": out_n / max(1e-6, wall),
        "codec": chosen_codec,
        "encode_hits": engine.encode_hits,
        "encode_runs": engine.encode_runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neon-rife",
        description="Zero-PyTorch, Zero-TensorRT universal CUDA Tensor Core / Metal RIFE 4.x CLI.",
    )
    parser.add_argument("-i", "--input", required=True, help="Input video path")
    parser.add_argument("-o", "--output", required=True, help="Output video path")
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="Path to RIFE weights (.pth, .pkl, .safetensors, or .onnx)",
    )
    parser.add_argument("-x", "--multiplier", type=int, default=2, help="Frame rate multiplier (default: 2)")
    parser.add_argument(
        "-s",
        "--scale",
        default="auto",
        help="Optical-flow scale: auto, 1.0, 0.75, 0.5, 0.25 (default: auto)",
    )
    parser.add_argument(
        "--scene-cut",
        type=float,
        default=0.25,
        help="Normalized L1 scene-cut threshold in [0, 1]; 0 disables (default: 0.25)",
    )
    parser.add_argument(
        "--codec",
        choices=("auto", "h264_nvenc", "hevc_nvenc", "libx264"),
        default="auto",
        help="Output video codec (default: auto)",
    )
    parser.add_argument("--crf", type=int, default=18, help="Quality value (CRF/CQ, default: 18)")
    parser.add_argument("--cache-dir", default=None, help="Optional tactic / engine cache directory")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)

    if args.multiplier < 2:
        parser.error("--multiplier must be >= 2")

    stats = _run_transcode(
        Path(args.input),
        Path(args.output),
        Path(args.model),
        multiplier=args.multiplier,
        scale=args.scale,
        scene_cut=args.scene_cut,
        codec=args.codec,
        crf=args.crf,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        no_cuda_graph=args.no_cuda_graph,
        quiet=args.quiet,
    )
    if not args.quiet:
        print(
            f"[neon-rife] Done: {stats['input_frames']} -> {stats['output_frames']} frames "
            f"({stats['width']}x{stats['height']}, {stats['in_fps']:.3f} -> {stats['out_fps']:.3f} fps) "
            f"in {stats['wall_seconds']:.2f}s ({stats['throughput_fps']:.1f} out-fps, codec={stats['codec']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
