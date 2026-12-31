"""Standalone ``neon-rife`` CLI for end-to-end GPU video frame interpolation.

Uses ``ffprobe`` + ``ffmpeg`` rawvideo RGB24 pipes for zero-PyTorch decoding and
automatic hardware encoding (NVENC on NVIDIA, VideoToolbox on Apple Silicon,
with ``libx264`` CPU fallback) plus audio stream copy.

Supports built-in model aliases (default ``4.26``, auto-downloaded & SHA-256
verified once on first use), ``--list-models``, and ``--bench`` for a
self-contained GPU / Metal quick benchmark.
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
from .hub import DEFAULT_MODEL, list_models, resolve_weights_path, weights_cache_dir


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
    elif codec == "h264_videotoolbox":
        vt_q = max(30, min(95, int(round(100 - crf * 1.8))))
        cmd.extend(["-c:v", "h264_videotoolbox", "-q:v", str(vt_q), "-pix_fmt", "yuv420p"])
    elif codec == "hevc_videotoolbox":
        vt_q = max(30, min(95, int(round(100 - crf * 1.8))))
        cmd.extend(["-c:v", "hevc_videotoolbox", "-q:v", str(vt_q), "-tag:v", "hvc1", "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p"])

    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd


def _has_encoder(ffmpeg: str, encoder: str) -> bool:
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


def _select_auto_codec(ffmpeg: str) -> str:
    if sys.platform == "darwin" and _has_encoder(ffmpeg, "h264_videotoolbox"):
        return "h264_videotoolbox"
    if _has_encoder(ffmpeg, "h264_nvenc"):
        return "h264_nvenc"
    return "libx264"


def _run_transcode(
    input_path: Path,
    output_path: Path,
    weights_or_model: str | Path,
    *,
    multiplier: int = 2,
    scale: str = "auto",
    scene_cut: float = 0.25,
    codec: str = "auto",
    crf: int = 18,
    cache_dir: Path | None = None,
    no_cuda_graph: bool = False,
    acc_mode: str | None = None,
    quiet: bool = False,
) -> dict[str, float | int | str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Please install FFmpeg.")

    weights_path = resolve_weights_path(weights_or_model, cache_dir=cache_dir, quiet=quiet)
    width, height, in_fps, nb_frames, has_audio = _probe_video(input_path)
    out_fps = in_fps * multiplier
    frame_bytes = width * height * 3

    chosen_codec = _select_auto_codec(ffmpeg) if codec == "auto" else codec

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with NeonRife(
        weights_path,
        scale=scale,
        cache_dir=cache_dir,
        use_cuda_graph=not no_cuda_graph,
        acc_mode=acc_mode,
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


def _print_models(cache_dir: Path | None = None) -> None:
    cdir = weights_cache_dir(cache_dir)
    print(f"Built-in auto-download RIFE 4.x models (cache: {cdir}):\n")
    print(f"{'Alias':<12} {'Size':>8}  {'Status':<15} Description")
    print("-" * 74)
    for m in list_models(cache_dir):
        tag = f"{m['name']}*" if m["default"] else str(m["name"])
        status = "[cached]" if m["cached"] else "[auto-download]"
        print(f"{tag:<12} {m['size_mb']:>5.1f} MB  {status:<15} {m['description']}")
    print(
        "\n* Default when -m / --model is omitted. Set HF_ENDPOINT=https://hf-mirror.com if needed.\n"
        "All 15 official Practical-RIFE 4.x checkpoints (4.7..4.26_heavy) are also supported via local file path."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neon-rife",
        description=(
            "Zero-PyTorch, Zero-TensorRT universal CUDA Tensor Core / Metal RIFE 4.x CLI. "
            "Quick start: `neon-rife -i input.mp4 -o out.mp4` or `neon-rife --bench`."
        ),
    )
    parser.add_argument("-i", "--input", default=None, help="Input video path")
    parser.add_argument("-o", "--output", default=None, help="Output video path")
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"Built-in model alias (default: {DEFAULT_MODEL}; auto-downloaded & SHA-256 verified) "
            "or local path to .pth / .pkl / .safetensors / .onnx weights"
        ),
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
        choices=("auto", "h264_nvenc", "hevc_nvenc", "h264_videotoolbox", "hevc_videotoolbox", "libx264"),
        default="auto",
        help="Output video codec (default: auto -> NVENC / VideoToolbox / libx264)",
    )
    parser.add_argument("--crf", type=int, default=18, help="Quality value (CRF/CQ, default: 18)")
    parser.add_argument(
        "--acc-mode",
        choices=("auto", "fp16", "fp32"),
        default=None,
        help="Tensor Core accumulator mode (default: auto -> fp16 with FP32 warp/blend)",
    )
    parser.add_argument("--cache-dir", default=None, help="Optional weights & tactic cache directory")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    parser.add_argument("--list-models", action="store_true", help="List built-in auto-downloadable models and exit")
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Run a self-contained GPU / Metal quick benchmark (no video file required)",
    )
    parser.add_argument(
        "--bench-res",
        default=None,
        help="Comma-separated benchmark profiles: 720p,1080p_s05,1080p,4k_s05,4k_s10 (default: 1080p,4k_s05)",
    )
    parser.add_argument(
        "--bench-seconds",
        type=float,
        default=1.5,
        help="Timed window in seconds per benchmark profile (default: 1.5)",
    )
    parser.add_argument("--bench-json", default=None, help="Optional path to save --bench results as JSON")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)

    cache_path = Path(args.cache_dir) if args.cache_dir else None

    if args.list_models:
        _print_models(cache_path)
        return 0

    if args.bench:
        from ._bench import run_quick_bench

        profiles = [p.strip() for p in args.bench_res.split(",") if p.strip()] if args.bench_res else None
        run_quick_bench(
            args.model,
            profiles=profiles,
            sample_seconds=float(args.bench_seconds),
            acc_mode=args.acc_mode,
            cache_dir=cache_path,
            no_cuda_graph=args.no_cuda_graph,
            json_out=Path(args.bench_json) if args.bench_json else None,
            quiet=args.quiet,
        )
        return 0

    if not args.input or not args.output:
        parser.error("the following arguments are required for video interpolation: -i/--input, -o/--output (or pass --bench / --list-models)")

    if args.multiplier < 2:
        parser.error("--multiplier must be >= 2")

    stats = _run_transcode(
        Path(args.input),
        Path(args.output),
        args.model,
        multiplier=args.multiplier,
        scale=args.scale,
        scene_cut=args.scene_cut,
        codec=args.codec,
        crf=args.crf,
        cache_dir=cache_path,
        no_cuda_graph=args.no_cuda_graph,
        acc_mode=args.acc_mode,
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
