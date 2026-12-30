"""Fetch the 15 RIFE weights used by the NeoRIFE Pareto benchmark.

Sources
-------
* Official Practical-RIFE Google Drive model list (MIT licence) snapshots from
  https://github.com/hzwer/Practical-RIFE (README history, 2024-08 / 2026-12).
  Those downloads are ZIP archives containing ``train_log/flownet.pkl`` plus
  the training code; only the ``flownet.pkl`` is kept (as ``weights/<name>.pth``).
* Community mirrors on Hugging Face for the ComfyUI "classic" checkpoints
  (rife47.pth / rife49.pth) and the 4.25 heavy safetensors conversion.

Notes
-----
* The HF 4.25 heavy safetensors uses ``blocks.N.*`` key names; the benchmark
  normalizes them to the canonical ``blockN.*`` names expected by NeoRIFE.
* ``rife48.pth`` is the official v4.8.1 ``flownet.pkl`` (no community
  "rife48.pth" file exists on the public mirrors we could find).

Run with a Python that has ``gdown`` and ``safetensors`` installed (system
Python is fine; this script never imports torch):

    python benchmarks/fetch_weights.py --dest weights
    python benchmarks/fetch_weights.py --dest weights --only rife418.pth

Already-existing destination files are skipped unless ``--force`` is passed.
Downloads go to a temporary ``.part`` file and are finalized on success.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# name -> (kind, id_or_url, note)
WEIGHTS: dict[str, tuple[str, str, str]] = {
    # --- ComfyUI classics ---------------------------------------------------
    "rife47.pth": (
        "url",
        "https://huggingface.co/marduk191/rife/resolve/main/rife47.pth",
        "HF mirror marduk191/rife (ComfyUI rife47.pth, 21.3 MB)",
    ),
    "rife48.pth": (
        "gdrive",
        "1wZa3SyegLPUwBQWmoDLM0MumWd2-ii63",
        "Official Practical-RIFE v4.8.1 release (2023-10-23)",
    ),
    "rife49.pth": (
        "url",
        "https://huggingface.co/marduk191/rife/resolve/main/rife49.pth",
        "HF mirror marduk191/rife (ComfyUI rife49.pth, 21.3 MB)",
    ),
    # --- Evolution curve ----------------------------------------------------
    "rife413_lite.pth": (
        "gdrive",
        "1l3lH9QxQQeZVWtBpdB22jgJ-0kmGvXra",
        "Official 4.13.lite (2023-11-27)",
    ),
    "rife415_lite.pth": (
        "gdrive",
        "1BoOF-qSEnTPDjpKG1sBTa6k7Sv5_-k7z",
        "Official 4.15.lite",
    ),
    "rife417_lite.pth": (
        "gdrive",
        "1e9Qb4rm20UAsO7h9VILDwrpvTSHWWW8b",
        "Official 4.17.lite",
    ),
    "rife418.pth": (
        "gdrive",
        "1octn-UVuEjXa_HlsIUbNeLTTvYCKbC_s",
        "Official 4.18 (2024-07-03)",
    ),
    "rife420.pth": (
        "gdrive",
        "11n3YR7-qCRZm9RDdwtqOTsgCJUHPuexA",
        "Official 4.20 (2024-07-24)",
    ),
    "rife422.pth": (
        "gdrive",
        "1qh2DSA9a1eZUTtZG9U9RQKO7N7OaUJ0_",
        "Official 4.22 standard",
    ),
    "rife425_lite.pth": (
        "gdrive",
        "1zlKblGuKNatulJNFf5jdB-emp9AqGK05",
        "Official 4.25 lite",
    ),
    "rife425.pth": (
        "gdrive",
        "1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg",
        "Official 4.25 standard (recommended)",
    ),
    "rife425_heavy.safetensors": (
        "url",
        "https://huggingface.co/emdashthreee/pix-vid-60fps-rife-comfy/resolve/main/"
        "frame_interpolation/rife_v4.25_heavy.safetensors",
        "HF safetensors conversion of the 4.25 heavy checkpoint (86.7 MB)",
    ),
    # --- Already present locally (kept here for a complete manifest) --------
    "rife422_lite.pth": (
        "local",
        "",
        "Pre-existing weights/rife422_lite.pth (official 4.22 lite)",
    ),
    "rife426.pth": (
        "local",
        "",
        "Pre-existing weights/rife426.pth (official 4.26)",
    ),
    "rife426_heavy.pth": (
        "local",
        "",
        "Pre-existing weights/rife426_heavy.pth (official 4.26 heavy)",
    ),
}


def _download_url(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "neo-rife-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def _download_gdrive(file_id: str, dest: Path) -> None:
    try:
        import gdown
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "gdown is required for Google Drive weights: pip install gdown"
        ) from exc
    code = gdown.download(id=file_id, output=str(dest), quiet=True)
    if not code:
        raise RuntimeError(f"gdown failed for {file_id}")


def _finalize(name: str, part: Path, dest: Path) -> None:
    """Turn a raw download into the canonical weight file."""
    if name == "rife425_heavy.safetensors":
        from safetensors.numpy import load_file, save_file

        sd = load_file(str(part))
        fixed = {re.sub(r"^blocks\.(\d+)\.", r"block\1.", k): v for k, v in sd.items()}
        tmp = dest.with_suffix(dest.suffix + ".norm")
        save_file(fixed, str(tmp))
        tmp.replace(dest)
        return
    if zipfile.is_zipfile(part):
        with zipfile.ZipFile(part) as z:
            members = [
                i
                for i in z.infolist()
                if i.filename.lower().endswith("flownet.pkl")
                and "__MACOSX" not in i.filename
            ]
            if len(members) == 1:
                dest.write_bytes(z.read(members[0]))
                return
    part.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--only", action="append", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.dest).resolve()
    root.mkdir(parents=True, exist_ok=True)
    names = args.only or list(WEIGHTS)
    todo = []
    for name in names:
        if name not in WEIGHTS:
            raise SystemExit(f"unknown weight: {name}")
        kind, ident, note = WEIGHTS[name]
        dest = root / name
        if kind == "local":
            print(f"[local]  {name}: {note}")
            continue
        if dest.exists() and dest.stat().st_size > 1024 and not args.force:
            print(f"[skip]   {name}: exists ({dest.stat().st_size} bytes)")
            continue
        todo.append((name, kind, ident, dest, note))

    for i, (name, kind, ident, dest, note) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {name}: {note}")
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            if kind == "url":
                _download_url(ident, part)
            elif kind == "gdrive":
                _download_gdrive(ident, part)
            else:
                raise ValueError(kind)
            _finalize(name, part, dest)
        except Exception as exc:
            part.unlink(missing_ok=True)
            print(f"  FAILED: {exc}", file=sys.stderr)
            return 1
        print(f"  -> {dest.stat().st_size} bytes")

    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
