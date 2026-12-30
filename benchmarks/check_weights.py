"""Validate the 15 RIFE weights used by the NeoRIFE Pareto benchmark.

For every weight in ``weights/`` this script records:

* file size + SHA-256
* exact parameter count (sum of state-dict element counts, divided by 1e6)
* the architecture inferred from the state dict (c_enc / c_feat / n_blocks /
  scales / activation / c_mid / n_convblocks)
* whether ``NeoRife(path, scale=1.0)`` can build its TensorRT engines and run one
  256x256 inference without raising. Legacy checkpoints whose state-dict naming
  is incompatible with the NeoRIFE v4 split-ONNX exporter are recorded as
  ``neo_rife_runnable: false`` with the concrete error; they remain available to
  the PyTorch FP16 baseline as cross-generation reference points.

Each inference probe runs in a child process (so a TensorRT crash cannot lose
the report) and its result is merged into ``benchmarks/results/weights_check.json``.

Usage (GPU venv):
    set NEO_RIFE_TRT_PATH=D:\\VSCODE\\TensorRT\\runtime\\cuda13\\bin;D:\\VSCODE\\TensorRT\\runtime\\vapoursynth\\vs-plugins\\vsmlrt-cuda
    D:\\VSCODE\\TensorRIFE\\.venv\\Scripts\\python.exe benchmarks\\check_weights.py
    ... check_weights.py --only rife418.pth
    ... check_weights.py --no-probe          # static metadata only (fast)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# (file name in weights/, benchmark label)
MODELS: list[tuple[str, str]] = [
    ("rife47.pth", "4.7"),
    ("rife48.pth", "4.8.1"),
    ("rife49.pth", "4.9"),
    ("rife413_lite.pth", "4.13_lite"),
    ("rife415_lite.pth", "4.15_lite"),
    ("rife417_lite.pth", "4.17_lite"),
    ("rife418.pth", "4.18"),
    ("rife420.pth", "4.20"),
    ("rife422.pth", "4.22"),
    ("rife422_lite.pth", "4.22_lite"),
    ("rife425_lite.pth", "4.25_lite"),
    ("rife425.pth", "4.25"),
    ("rife425_heavy.safetensors", "4.25_heavy"),
    ("rife426.pth", "4.26"),
    ("rife426_heavy.pth", "4.26_heavy"),
]

DEFAULT_OUT = REPO_ROOT / "benchmarks" / "results" / "weights_check.json"
DEFAULT_CACHE = REPO_ROOT / "benchmarks" / "_work" / "trt_cache"


def _load_state_dict(path: Path):
    from neo_rife.weights import load_pth_state_dict, load_safetensors_state_dict

    if path.suffix.lower() == ".safetensors":
        return load_safetensors_state_dict(path)
    return load_pth_state_dict(path)


def static_info(path: Path) -> dict:
    from neo_rife.spec import infer_spec_from_state_dict
    from neo_rife.weights import file_sha256

    info: dict = {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
    t0 = time.perf_counter()
    try:
        sd = _load_state_dict(path)
        info["state_dict_load_s"] = round(time.perf_counter() - t0, 2)
        info["n_tensors"] = len(sd)
        info["params_m"] = round(sum(int(v.size) for v in sd.values()) / 1e6, 4)
        try:
            sp = infer_spec_from_state_dict(sd, name=path.stem)
            info["spec"] = {
                "name": sp.name,
                "c_enc": sp.c_enc,
                "c_feat": sp.c_feat,
                "scales": list(sp.scales),
                "modulo": sp.modulo,
                "prune_all_blocks": sp.prune_all_blocks,
                "c_mid": sp.c_mid,
                "n_convblocks": sp.n_convblocks,
                "activation": sp.activation,
                "leaky_alpha": sp.leaky_alpha,
            }
            info["c_enc"] = sp.c_enc
            info["c_feat"] = sp.c_feat
            info["n_blocks"] = sp.n_blocks
            info["scales"] = list(sp.scales)
            info["activation"] = sp.activation
            info["c_mid"] = sp.c_mid
            info["n_convblocks"] = sp.n_convblocks
            info["spec_ok"] = True
            info["spec_error"] = None
        except Exception as exc:  # legacy IFNet layouts
            info["spec_ok"] = False
            info["spec_error"] = f"{type(exc).__name__}: {exc}"
        # A few raw key names help explain legacy layouts in the report.
        keys = list(sd.keys())
        info["legacy_encode_keys"] = [k for k in keys if k.startswith("encode")][:8]
        info["has_encode_cnn3_bias"] = "encode.cnn3.bias" in sd
        del sd
    except Exception as exc:
        info["spec_ok"] = False
        info["spec_error"] = f"{type(exc).__name__}: {exc}"
    return info


def probe_one(path: Path, cache_dir: Path, size: int) -> dict:
    """Build engines + run one inference in this process. Returns a dict."""
    import numpy as np

    result: dict = {"neo_rife_runnable": False, "probe_error": None}
    t0 = time.perf_counter()
    rife = None
    try:
        from neo_rife import NeoRife

        rife = NeoRife(path, scale=1.0, cache_dir=cache_dir)
        result["engine_ready_s"] = round(time.perf_counter() - t0, 2)
        rng = np.random.default_rng(42)
        a = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        b = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        t1 = time.perf_counter()
        out = rife.interpolate_pair(a, b, 0.5)
        try:
            from cuda.bindings import runtime as rt

            rt.cudaDeviceSynchronize()
        except Exception:
            pass
        result["first_infer_s"] = round(time.perf_counter() - t1, 3)
        ok = (
            getattr(out, "shape", None) == a.shape
            and getattr(out, "dtype", None) == a.dtype
        )
        result["neo_rife_runnable"] = bool(ok)
        result["out_shape"] = list(getattr(out, "shape", ()))
        result["out_dtype"] = str(getattr(out, "dtype", None))
        if not ok:
            result["probe_error"] = "output shape/dtype mismatch"
    except Exception as exc:
        result["probe_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if rife is not None:
            try:
                rife.close()
            except Exception:
                pass
    return result


def _merge_into(out_path: Path, records: list[dict], meta: dict) -> None:
    existing: dict = {}
    if out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    by_file = {r["file"]: r for r in existing.get("weights", [])}
    for r in records:
        by_file[r["file"]] = r
    ordered = [by_file[f] for f, _ in MODELS if f in by_file]
    payload = {
        "schema": 1,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "note": "NeoRIFE native runnability probe at 256x256, scale=1.0; legacy "
        "weights that cannot be exported are kept for the PyTorch FP16 baseline.",
        **meta,
        "count": len(ordered),
        "weights": ordered,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--only", action="append", default=None)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--probe-timeout", type=int, default=1800)
    args = ap.parse_args(argv)

    wdir = Path(args.weights_dir)
    out = Path(args.out)
    cache = Path(args.cache_dir)
    todo = [(f, lab) for f, lab in MODELS if not args.only or f in args.only or lab in args.only]

    meta = {"probe_size": args.size, "probe_scale": 1.0}
    try:
        import torch as _torch  # noqa: F401  (only to read the GPU name if present)

        if _torch.cuda.is_available():
            meta["gpu"] = _torch.cuda.get_device_name(0)
    except Exception:
        pass

    records = []
    for i, (fname, label) in enumerate(todo, 1):
        p = wdir / fname
        print(f"[{i}/{len(todo)}] {label}: {fname}", flush=True)
        if not p.is_file():
            rec = {"file": fname, "label": label, "exists": False}
            records.append(rec)
            print("   MISSING")
            continue
        rec = static_info(p)
        rec["label"] = label
        rec["exists"] = True
        print(
            "   size=%d params_m=%s spec_ok=%s%s"
            % (
                rec["size_bytes"],
                rec.get("params_m"),
                rec.get("spec_ok"),
                "" if rec.get("spec_ok") else f" ({rec.get('spec_error')})",
            ),
            flush=True,
        )
        if args.no_probe:
            rec["neo_rife_runnable"] = None
            rec["probe_error"] = "skipped (--no-probe)"
        elif not rec.get("spec_ok"):
            rec["neo_rife_runnable"] = False
            rec["probe_error"] = f"unsupported architecture for NeoRIFE exporter: {rec.get('spec_error')}"
        else:
            # Probe in a child process so a hard TensorRT failure cannot abort the report.
            tmp = out.parent / f"_probe_{fname}.json"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.unlink(missing_ok=True)
            t0 = time.perf_counter()
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--probe-child",
                str(p),
                str(cache),
                str(tmp),
                str(args.size),
            ]
            try:
                cp = subprocess.run(cmd, timeout=args.probe_timeout, capture_output=True, text=True)
                if tmp.is_file():
                    rec.update(json.loads(tmp.read_text(encoding="utf-8")))
                else:
                    rec["neo_rife_runnable"] = False
                    rec["probe_error"] = (
                        f"probe child exited {cp.returncode} without a result: "
                        + (cp.stderr or cp.stdout or "")[-800:]
                    )
            except subprocess.TimeoutExpired:
                rec["neo_rife_runnable"] = False
                rec["probe_error"] = f"probe timed out after {args.probe_timeout}s"
            rec["probe_wall_s"] = round(time.perf_counter() - t0, 2)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            print(
                "   runnable=%s%s (%.1fs)"
                % (
                    rec.get("neo_rife_runnable"),
                    "" if rec.get("neo_rife_runnable") else f" err={str(rec.get('probe_error'))[:200]}",
                    rec.get("probe_wall_s", 0.0),
                ),
                flush=True,
            )
        records.append(rec)
        _merge_into(out, records, meta)

    _merge_into(out, records, meta)
    ok = sum(1 for r in records if r.get("neo_rife_runnable") is True)
    print(f"\nwrote {out}  (runnable {ok}/{len(records)})")
    return 0


def _probe_child(argv: list[str]) -> int:
    path = Path(argv[0])
    cache = Path(argv[1])
    out = Path(argv[2])
    size = int(argv[3])
    res = probe_one(path, cache, size)
    out.write_text(json.dumps(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--probe-child":
        raise SystemExit(_probe_child(sys.argv[2:]))
    raise SystemExit(main())
