"""Download and prepare SNU-FILM (4 tiers, 2,623 unique PNGs) and DAVIS-90.

Downloads only the exact 2,623 frames referenced by ``test-{easy,medium,hard,extreme}.txt``
from HuggingFace ``xypeng9903/SNU_FILM`` using a resumable multi-threaded worker pool,
and extracts/prepares ``Davis90.zip`` (downloaded from ``zhengqp/video_interpolation``)
into ``benchmarks/_work/datasets/``.

All downloaded datasets live under ``benchmarks/_work/`` which is gitignored.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = REPO_ROOT / "benchmarks" / "_work" / "datasets"
SNU_ROOT = DATASETS_ROOT / "snu_film"
DAVIS_ZIP = DATASETS_ROOT / "Davis90.zip"
DAVIS_ROOT = DATASETS_ROOT / "davis90"

SNU_BASE = "https://huggingface.co/datasets/xypeng9903/SNU_FILM/resolve/main"
SNU_SPLITS = ("test-easy.txt", "test-medium.txt", "test-hard.txt", "test-extreme.txt")
DAVIS_URL = "https://huggingface.co/datasets/zhengqp/video_interpolation/resolve/main/test/Davis90.zip"


def _download_bytes(url: str, timeout: float = 30.0, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 NeoRIFE-Bench"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 * (attempt + 1), 8.0))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def fetch_snu_film(workers: int = 16) -> int:
    SNU_ROOT.mkdir(parents=True, exist_ok=True)
    uniq_rel: set[str] = set()
    for split in SNU_SPLITS:
        sp = SNU_ROOT / split
        if not sp.is_file() or sp.stat().st_size == 0:
            data = _download_bytes(f"{SNU_BASE}/{split}")
            sp.write_bytes(data)
        txt = sp.read_text(encoding="utf-8")
        for line in txt.splitlines():
            line = line.strip()
            if not line:
                continue
            for tok in line.split():
                rel = tok.removeprefix("data/SNU-FILM/").lstrip("/")
                uniq_rel.add(rel)

    items = sorted(uniq_rel)
    todo: list[tuple[str, Path]] = []
    for rel in items:
        dst = SNU_ROOT / rel
        if dst.is_file() and dst.stat().st_size > 100:
            continue
        todo.append((rel, dst))

    print(f"[SNU-FILM] total unique frames: {len(items)}, already present: {len(items) - len(todo)}, to download: {len(todo)}", flush=True)
    if not todo:
        return 0

    t0 = time.perf_counter()
    done = 0
    total_bytes = 0
    failed: list[tuple[str, str]] = []

    def _one(item: tuple[str, Path]) -> tuple[str, int, str | None]:
        rel, dst = item
        url = f"{SNU_BASE}/{urllib.parse.quote(rel, safe='/')}"
        try:
            data = _download_bytes(url, timeout=45.0, retries=5)
            if len(data) < 100 or not data.startswith(b"\x89PNG"):
                return rel, 0, f"unexpected payload ({len(data)} bytes)"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".png.part")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            return rel, len(data), None
        except Exception as exc:
            return rel, 0, str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, it) for it in todo]
        for fut in concurrent.futures.as_completed(futs):
            rel, nbytes, err = fut.result()
            done += 1
            if err:
                failed.append((rel, err))
            else:
                total_bytes += nbytes
            if done % 200 == 0 or done == len(todo):
                dt = max(time.perf_counter() - t0, 1e-6)
                mb = total_bytes / (1024 * 1024)
                print(
                    f"  [SNU-FILM] {done}/{len(todo)} ({mb:.1f} MB, {mb / dt:.2f} MB/s, failed={len(failed)})",
                    flush=True,
                )

    if failed:
        print(f"[SNU-FILM] FAILED {len(failed)} files; sample: {failed[:5]}", file=sys.stderr)
        return 1
    print(f"[SNU-FILM] complete in {time.perf_counter() - t0:.1f}s ({total_bytes / 1048576:.1f} MB)", flush=True)
    return 0


def extract_davis90() -> int:
    if not DAVIS_ZIP.is_file():
        print(f"[DAVIS-90] {DAVIS_ZIP} not found; downloading...", flush=True)
        DAVIS_ZIP.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        req = urllib.request.Request(DAVIS_URL, headers={"User-Agent": "Mozilla/5.0 NeoRIFE-Bench"})
        tmp = DAVIS_ZIP.with_suffix(".zip.part")
        done = 0
        with urllib.request.urlopen(req, timeout=60.0) as resp, open(tmp, "wb") as f:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
        os.replace(tmp, DAVIS_ZIP)
        print(f"[DAVIS-90] downloaded {done / 1048576:.1f} MB in {time.perf_counter() - t0:.1f}s", flush=True)

    DAVIS_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DAVIS_ZIP, "r") as zf:
        names = zf.namelist()
        img_names = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"[DAVIS-90] zip entries={len(names)}, images={len(img_names)}, sample={img_names[:3]}", flush=True)
        t0 = time.perf_counter()
        zf.extractall(DAVIS_ROOT)
        print(f"[DAVIS-90] extracted to {DAVIS_ROOT} in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snu", action="store_true", help="Download SNU-FILM referenced frames")
    ap.add_argument("--davis", action="store_true", help="Extract (and download if missing) DAVIS-90")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args(argv)
    if not args.snu and not args.davis:
        args.snu = args.davis = True
    rc = 0
    if args.snu:
        rc |= fetch_snu_film(workers=args.workers)
    if args.davis:
        rc |= extract_davis90()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
