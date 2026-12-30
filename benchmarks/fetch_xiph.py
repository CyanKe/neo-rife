"""Fetch the 8 canonical Xiph-4K / Xiph-2K VFI benchmark clips (Niklaus / Softmax Splatting).

Downloads the prefix (first ``--frames``, default 100, frames) of each official
``media.xiph.org`` Y4M sequence with resumable HTTP Range requests into
``benchmarks/_work/xiph/_src/``, then encodes lossless FFV1 (yuv420p) even-input
(50f) and odd-GT (50f) streams locally in a single pass for three standard
protocols:

* ``2k``      -- 2048x1080 area-resized (standard paper "Xiph-2K")
* ``4k_crop`` -- 2048x1080 center-cropped from 4096x2160 (standard paper "Xiph-4K")
* ``4k``      -- native 4096x2160 (for native 4K scale=auto=0.5 evaluation)

Outputs live under ``benchmarks/_work/xiph/`` (gitignored).

Progress is shown as a live per-clip bar. Press ``p`` to pause/resume in place.
Ctrl+C stops cleanly and keeps the partial raw bytes in ``_src/*.y4m.part``, so
re-running the same command resumes from the same byte offset (also after a
proxy switch). The proxy defaults to ``$XIPH_PROXY`` or ``http://127.0.0.1:7897``;
pass ``--proxy ""`` to connect directly.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
XIPH_ROOT = REPO_ROOT / "benchmarks" / "_work" / "xiph"
SRC_ROOT = XIPH_ROOT / "_src"

CLIPS: list[tuple[str, str]] = [
    ("BoxingPractice", "https://media.xiph.org/video/derf/ElFuente/Netflix_BoxingPractice_4096x2160_60fps_10bit_420.y4m"),
    ("Crosswalk", "https://media.xiph.org/video/derf/ElFuente/Netflix_Crosswalk_4096x2160_60fps_10bit_420.y4m"),
    ("DrivingPOV", "https://media.xiph.org/video/derf/Chimera/Netflix_DrivingPOV_4096x2160_60fps_10bit_420.y4m"),
    ("FoodMarket", "https://media.xiph.org/video/derf/ElFuente/Netflix_FoodMarket_4096x2160_60fps_10bit_420.y4m"),
    ("FoodMarket2", "https://media.xiph.org/video/derf/ElFuente/Netflix_FoodMarket2_4096x2160_60fps_10bit_420.y4m"),
    ("RitualDance", "https://media.xiph.org/video/derf/ElFuente/Netflix_RitualDance_4096x2160_60fps_10bit_420.y4m"),
    ("SquareAndTimelapse", "https://media.xiph.org/video/derf/ElFuente/Netflix_SquareAndTimelapse_4096x2160_60fps_10bit_420.y4m"),
    ("Tango", "https://media.xiph.org/video/derf/ElFuente/Netflix_Tango_4096x2160_60fps_10bit_420.y4m"),
]

FFV1_ARGS = ["-an", "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "24", "-slicecrc", "1", "-pix_fmt", "yuv420p"]

FRAME_HDR = b"FRAME\n"
UA = "neo-rife-xiph-fetch/1.0"
CHUNK = 256 * 1024          # HTTP read size per progress update
READ_TIMEOUT = 30           # seconds without bytes before a connection is retried
MAX_RETRIES = 8
HOLD_POLL = 0.2


class Stopped(Exception):
    """Raised inside workers when the run is interrupted."""


class Control:
    def __init__(self) -> None:
        self.paused = threading.Event()   # set == paused
        self.stop = threading.Event()     # set == shutting down


def _fmt_eta(sec: float) -> str:
    if sec != sec or sec <= 0 or sec == float("inf"):
        return "--:--"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _enable_vt() -> None:
    """Turn on ANSI escape processing for the Windows console."""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)
    except Exception:
        pass


class Board:
    """Live per-clip status block: ANSI redraw on a TTY, periodic plain lines otherwise."""

    def __init__(self, tty: bool, ctrl: Control) -> None:
        self.tty = tty
        self.ctrl = ctrl
        self._unicode = False
        if tty:
            try:
                "█░".encode(sys.stdout.encoding or "utf-8")
                self._unicode = True
            except Exception:
                pass
        self._lock = threading.Lock()
        self._rows: dict[str, dict] = {}
        self._order: list[str] = []
        self._drawn = 0
        self._stop = threading.Event()
        self._plain_at: dict[str, float] = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def update(self, name: str, **kw) -> None:
        with self._lock:
            row = self._rows.get(name)
            if row is None:
                self._rows[name] = row = {
                    "state": "queued", "pos": 0, "total": 0, "speed": 0.0,
                    "msg": "", "t": 0.0, "p": 0,
                }
                self._order.append(name)
            if kw.get("state") == "downloading" and row["state"] != "downloading":
                row.update(speed=0.0, t=0.0, p=kw.get("pos", row["pos"]))
            if "pos" in kw and kw["pos"] != row["pos"]:
                now = time.monotonic()
                if row["t"] and now - row["t"] >= 0.5:
                    inst = (kw["pos"] - row["p"]) / (now - row["t"])
                    row["speed"] = inst if row["speed"] <= 0 else 0.7 * row["speed"] + 0.3 * inst
                    row["t"], row["p"] = now, kw["pos"]
                elif not row["t"]:
                    row["t"], row["p"] = now, kw["pos"]
            row.update(kw)

    def _line(self, name: str, row: dict) -> str:
        st = row["state"]
        if st == "queued":
            return f"{name:<18s}  waiting..."
        if st == "encoding":
            return f"{name:<18s}  encoding FFV1 (6 streams)..."
        if st == "done":
            return f"[OK]   {name:<18s} {row['msg']}"
        if st == "error":
            return f"[ERR]  {name:<18s} {row['msg'].replace(chr(10), ' ')}"
        if st == "stopped":
            return f"{name:<18s}  stopped (partial kept) - rerun to resume"
        # downloading
        total = row["total"] or 1
        frac = min(1.0, row["pos"] / total)
        width = 20
        on, off = ("█", "░") if self._unicode else ("#", "-")
        fill = int(frac * width)
        head = (f"{name:<18s}  [{on * fill}{off * (width - fill)}] {frac * 100:5.1f}% "
                f"{row['pos'] / 1e9:4.2f}/{total / 1e9:.2f} GB")
        if self.ctrl.stop.is_set():
            return head + "  STOPPED - rerun to resume"
        if self.ctrl.paused.is_set():
            return head + "  PAUSED (press p to resume)"
        spd = row["speed"]
        if spd > 1000:
            return head + f"  {spd / 1e6:5.2f} MB/s  ETA {_fmt_eta((total - row['pos']) / spd)}"
        return head + "  ..."

    def _snapshot(self) -> list[tuple[str, dict]]:
        with self._lock:
            return [(n, dict(self._rows[n])) for n in self._order]

    def _render_tty(self) -> None:
        snap = self._snapshot()
        if not snap:
            return
        out = f"\x1b[{self._drawn}A" if self._drawn else ""
        for n, r in snap:
            out += f"\r\x1b[2K{self._line(n, r)}\n"
        sys.stdout.write(out)
        sys.stdout.flush()
        self._drawn = len(snap)

    def _render_plain(self) -> None:
        now = time.monotonic()
        for n, r in self._snapshot():
            if r["state"] != "downloading" or now - self._plain_at.get(n, 0.0) < 5.0:
                continue
            self._plain_at[n] = now
            total = r["total"] or 1
            spd = r["speed"]
            eta = _fmt_eta((total - r["pos"]) / spd) if spd > 1000 else "--:--"
            print(f"[{n}] {r['pos'] / total * 100:5.1f}% {r['pos'] / 1e9:.2f}/{total / 1e9:.2f} GB "
                  f"{spd / 1e6:.2f} MB/s ETA {eta}", flush=True)

    def _loop(self) -> None:
        while not self._stop.wait(0.5):
            if self.tty:
                self._render_tty()
            else:
                self._render_plain()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
        if self.tty and self._drawn:
            self._render_tty()
            sys.stdout.write("\n")
            sys.stdout.flush()


def _toggle_pause(ctrl: Control) -> None:
    if ctrl.paused.is_set():
        ctrl.paused.clear()
    else:
        ctrl.paused.set()


def _keyboard_watch(ctrl: Control) -> None:
    """Toggle pause on 'p'/'P' while the process owns an interactive console."""
    try:
        if os.name == "nt":
            import msvcrt
            while not ctrl.stop.is_set():
                if msvcrt.kbhit():
                    if msvcrt.getwch() in ("p", "P"):
                        _toggle_pause(ctrl)
                ctrl.stop.wait(0.1)
        else:
            import select
            import termios
            import tty
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                while not ctrl.stop.is_set():
                    r, _, _ = select.select([sys.stdin], [], [], 0.2)
                    if r and sys.stdin.read(1) in ("p", "P"):
                        _toggle_pause(ctrl)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except Exception:
        pass


def _out_paths(name: str) -> dict[str, Path]:
    return {
        "2k_even": XIPH_ROOT / "2k" / f"{name}_even.mkv",
        "2k_gt": XIPH_ROOT / "2k" / f"{name}_gt_odd.mkv",
        "4k_crop_even": XIPH_ROOT / "4k_crop" / f"{name}_even.mkv",
        "4k_crop_gt": XIPH_ROOT / "4k_crop" / f"{name}_gt_odd.mkv",
        "4k_even": XIPH_ROOT / "4k" / f"{name}_even.mkv",
        "4k_gt": XIPH_ROOT / "4k" / f"{name}_gt_odd.mkv",
    }


def _make_opener(proxy: str) -> urllib.request.OpenerDirector:
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    else:
        handler = urllib.request.ProxyHandler({})  # ignore env/system proxies, go direct
    return urllib.request.build_opener(handler)


def _read_y4m_layout(opener: urllib.request.OpenerDirector, url: str) -> tuple[int, int]:
    """Return (header length, bytes per frame) from the remote Y4M header."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-4095", "User-Agent": UA})
    with opener.open(req, timeout=READ_TIMEOUT) as r:
        if r.status not in (200, 206):
            raise RuntimeError(f"header probe: HTTP {r.status}")
        data = r.read()
    if not data.startswith(b"YUV4MPEG2 "):
        raise RuntimeError("remote file is not a YUV4MPEG2 stream")
    nl = data.find(b"\n")
    if nl < 0:
        raise RuntimeError("Y4M header not terminated within 4096 bytes")
    # Y4M header params are single-letter keys glued to their value: W4096 H2160 C420p10
    tokens = {t[0]: t[1:] for t in data[:nl].decode("ascii", "replace").split()[1:] if len(t) > 1}
    w, h = int(tokens["W"]), int(tokens["H"])
    c = tokens.get("C", "420jpeg")
    depth = int(c.split("p", 1)[1]) if "p" in c else 8
    bps = 2 if depth > 8 else 1
    if c.startswith("420"):
        samples = w * h + 2 * (w // 2) * (h // 2)
    elif c.startswith("422"):
        samples = w * h + 2 * (w // 2) * h
    elif c.startswith("444"):
        samples = w * h * 3
    else:
        raise RuntimeError(f"unsupported Y4M chroma {c!r}")
    if data[nl + 1:nl + 1 + len(FRAME_HDR)] != FRAME_HDR:
        raise RuntimeError(f"unsupported Y4M frame header {data[nl + 1:nl + 13]!r}")
    return nl + 1, samples * bps


def _verify_part(part: Path, hdr_len: int, frame_bytes: int, frames: int) -> None:
    stride = frame_bytes + len(FRAME_HDR)
    expected = hdr_len + frames * stride
    size = part.stat().st_size
    if size != expected:
        raise RuntimeError(f"{part.name}: size {size} != expected {expected}; delete it to re-download")
    with open(part, "rb") as f:
        for i in range(frames):
            f.seek(hdr_len + i * stride)
            if f.read(len(FRAME_HDR)) != FRAME_HDR:
                raise RuntimeError(f"{part.name}: missing FRAME header at frame {i}; delete it to re-download")


def download_prefix(name: str, url: str, frames: int, proxy: str, board: Board, ctrl: Control) -> Path:
    """Download header + ``frames`` raw Y4M frames into a resumable .part file."""
    SRC_ROOT.mkdir(parents=True, exist_ok=True)
    part = SRC_ROOT / f"{name}.y4m.part"
    opener = _make_opener(proxy)
    hdr_len, frame_bytes = _read_y4m_layout(opener, url)
    needed = hdr_len + frames * (frame_bytes + len(FRAME_HDR))

    pos = part.stat().st_size if part.is_file() else 0
    if pos > needed:
        with open(part, "r+b") as f:
            f.truncate(needed)
        pos = needed
    board.update(name, state="downloading", pos=pos, total=needed)
    attempt = 0
    while pos < needed:
        if ctrl.stop.is_set():
            raise Stopped()
        if ctrl.paused.is_set():
            while ctrl.paused.is_set() and not ctrl.stop.is_set():
                time.sleep(HOLD_POLL)
            if ctrl.stop.is_set():
                raise Stopped()
        start_pos = pos
        err: Exception | None = None
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={pos}-{needed - 1}", "User-Agent": UA})
            with opener.open(req, timeout=READ_TIMEOUT) as r:
                if r.status == 200:          # Range ignored: restart from byte 0
                    pos = start_pos = 0
                    mode = "wb"
                elif r.status == 206:
                    mode = "ab"
                    m = re.match(r"bytes (\d+)-", r.headers.get("Content-Range", ""))
                    if not m or int(m.group(1)) != pos:
                        raise RuntimeError(
                            f"unexpected Content-Range {r.headers.get('Content-Range')!r} at offset {pos}")
                else:
                    raise RuntimeError(f"HTTP {r.status}")
                with open(part, mode) as f:
                    while pos < needed:
                        if ctrl.stop.is_set() or ctrl.paused.is_set():
                            break
                        chunk = r.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        pos += len(chunk)
                        board.update(name, pos=pos)
                    f.flush()
        except Stopped:
            raise
        except Exception as exc:            # network errors, timeouts, HTTP errors
            err = exc
        if ctrl.stop.is_set() or ctrl.paused.is_set():
            continue                        # top of loop handles pause / stop
        if pos >= needed:
            break
        if pos > start_pos:
            attempt = 0                     # progress was made; reconnect right away
            continue
        attempt += 1
        if attempt > MAX_RETRIES:
            reason = f": {err}" if err is not None else " (connection closed early)"
            raise RuntimeError(f"download failed after {attempt} attempts{reason}")
        delay = min(2 ** attempt, 20)
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline and not ctrl.stop.is_set() and not ctrl.paused.is_set():
            time.sleep(HOLD_POLL)
    _verify_part(part, hdr_len, frame_bytes, frames)
    return part


def encode_clip(name: str, part: Path, frames: int, board: Board) -> tuple[float, float]:
    outs = _out_paths(name)
    for p in outs.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    tmp = {k: p.with_suffix(".tmp.mkv") for k, p in outs.items()}

    fc = (
        f"[0:v]trim=end_frame={frames},setpts=PTS-STARTPTS,format=yuv420p,split=3[s4k][s2k][scrop];"
        f"[s2k]scale=2048:1080:flags=area,split=2[k2e][k2o];"
        f"[k2e]select='not(mod(n\\,2))',setpts=N/30/TB[out_2k_e];"
        f"[k2o]select='mod(n\\,2)',setpts=N/30/TB[out_2k_o];"
        f"[scrop]crop=2048:1080:1024:540,split=2[ce][co];"
        f"[ce]select='not(mod(n\\,2))',setpts=N/30/TB[out_c_e];"
        f"[co]select='mod(n\\,2)',setpts=N/30/TB[out_c_o];"
        f"[s4k]split=2[f4e][f4o];"
        f"[f4e]select='not(mod(n\\,2))',setpts=N/30/TB[out_4k_e];"
        f"[f4o]select='mod(n\\,2)',setpts=N/30/TB[out_4k_o]"
    )
    half = frames // 2
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "yuv4mpegpipe", "-i", str(part),
        "-filter_complex", fc,
        "-map", "[out_2k_e]", "-r", "30", "-frames:v", str(half), *FFV1_ARGS, str(tmp["2k_even"]),
        "-map", "[out_2k_o]", "-r", "30", "-frames:v", str(half), *FFV1_ARGS, str(tmp["2k_gt"]),
        "-map", "[out_c_e]", "-r", "30", "-frames:v", str(half), *FFV1_ARGS, str(tmp["4k_crop_even"]),
        "-map", "[out_c_o]", "-r", "30", "-frames:v", str(half), *FFV1_ARGS, str(tmp["4k_crop_gt"]),
        "-map", "[out_4k_e]", "-r", "30", "-frames:v", str(half), *FFV1_ARGS, str(tmp["4k_even"]),
        "-map", "[out_4k_o]", "-r", "30", "-frames:v", str(half), *FFV1_ARGS, str(tmp["4k_gt"]),
    ]
    board.update(name, state="encoding")
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if cp.returncode != 0:
        for p in tmp.values():
            p.unlink(missing_ok=True)
        raise RuntimeError(f"{name} ffmpeg failed ({cp.returncode}): {cp.stderr.strip()[-600:]}")
    for k, p in tmp.items():
        p.replace(outs[k])
    mb = sum(p.stat().st_size for p in outs.values()) / 1e6
    return dt, mb


def fetch_clip(name: str, url: str, frames: int = 100, force: bool = False,
               proxy: str = "", board: Board | None = None,
               ctrl: Control | None = None) -> tuple[str, float, str]:
    assert board is not None and ctrl is not None
    outs = _out_paths(name)
    if not force and all(p.is_file() and p.stat().st_size > 100_000 for p in outs.values()):
        board.update(name, state="done", msg="cached")
        return name, 0.0, "cached"

    t0 = time.perf_counter()
    part = download_prefix(name, url, frames, proxy, board, ctrl)
    dl_dt = time.perf_counter() - t0
    enc_dt, mb = encode_clip(name, part, frames, board)
    part.unlink(missing_ok=True)            # free the raw bytes once encoded
    return name, time.perf_counter() - t0, f"ok ({mb:.1f} MB, dl {dl_dt:.0f}s, enc {enc_dt:.0f}s)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma-separated clip names")
    ap.add_argument("--frames", type=int, default=100, help="raw frames to fetch per clip (even, default 100)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="re-download and re-encode even if outputs exist")
    ap.add_argument(
        "--proxy",
        default=os.environ.get("XIPH_PROXY", "http://127.0.0.1:7897"),
        help="proxy URL for downloads; '' = direct (default: $XIPH_PROXY or http://127.0.0.1:7897)",
    )
    args = ap.parse_args(argv)
    if args.frames < 2 or args.frames % 2:
        ap.error("--frames must be an even number >= 2")

    wanted = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    todo = [(n, u) for n, u in CLIPS if wanted is None or n in wanted]
    if not todo:
        raise SystemExit("no clips matched --only")

    proxy = args.proxy.strip()
    tty = sys.stdout.isatty()
    if tty and os.name == "nt":
        _enable_vt()
    ctrl = Control()
    board = Board(tty, ctrl)
    if tty and sys.stdin is not None and sys.stdin.isatty():
        threading.Thread(target=_keyboard_watch, args=(ctrl,), daemon=True).start()
    print(f"Fetching {len(todo)} Xiph clips ({args.frames} frames each, workers={args.workers}, "
          f"proxy={proxy or 'direct'}). Press p to pause/resume, Ctrl+C to stop; "
          f"both keep partial data for resume.", flush=True)
    board.start()

    ex = ThreadPoolExecutor(max_workers=max(1, args.workers))
    futs = {ex.submit(fetch_clip, n, u, args.frames, args.force, proxy, board, ctrl): n for n, u in todo}
    failed: list[str] = []
    interrupted = False
    try:
        for fut in as_completed(futs):
            n = futs[fut]
            try:
                _, dt, msg = fut.result()
                board.update(n, state="done", msg="cached" if msg == "cached" else f"{dt:6.1f}s  {msg}")
            except Stopped:
                board.update(n, state="stopped")
            except Exception as exc:
                board.update(n, state="error", msg=str(exc))
                failed.append(n)
    except KeyboardInterrupt:
        interrupted = True
        ctrl.stop.set()
        ctrl.paused.clear()
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        board.stop()

    if interrupted:
        print(f"Stopped. Partial downloads kept in {SRC_ROOT} - re-run the same command "
              f"(e.g. with a new --proxy) to resume.", flush=True)
        return 130
    if failed:
        print(f"Failed: {', '.join(failed)} (partial data kept in {SRC_ROOT})", flush=True)
        return 1
    print(f"Done: {len(todo)}/{len(todo)} clips ready under {XIPH_ROOT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
