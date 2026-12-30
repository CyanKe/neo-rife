"""Generate restrained, editorial Kurnal-style SVG charts and slow-pan comparison PNG for NeoRIFE docs."""
from __future__ import annotations

from pathlib import Path
import struct
import zlib

import numpy as np

DOCS_DIR = Path(__file__).resolve().parent
ASSETS_DIR = DOCS_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _write_png_rgb(path: Path, rgb_u8: np.ndarray) -> None:
    """Zero-dependency lossless RGB PNG writer."""
    h, w, c = rgb_u8.shape
    assert c == 3 and rgb_u8.dtype == np.uint8
    raw = b"".join(b"\x00" + rgb_u8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _inferno_like_lut(v: np.ndarray) -> np.ndarray:
    """Restrained dark-to-amber-white perceptual LUT for residual error maps (v in [0, 1])."""
    t = np.clip(v, 0.0, 1.0)
    stops = np.array([0.0, 0.35, 0.70, 1.0], dtype=np.float32)
    cols = np.array(
        [
            [17, 19, 23],
            [92, 45, 80],
            [200, 90, 50],
            [246, 230, 180],
        ],
        dtype=np.float32,
    )
    out = np.empty(t.shape + (3,), dtype=np.float32)
    for ch in range(3):
        out[..., ch] = np.interp(t, stops, cols[:, ch])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def build_slowpan_png(crops_npz: Path, out_png: Path) -> None:
    """Render side-by-side real slow-pan crop (top) and 16x residual error map (bottom)."""
    data = np.load(crops_npz)
    gt = data["gt"].transpose(1, 2, 0)
    pt = data["pt_fp16"].transpose(1, 2, 0)
    neo = data["neo"].transpose(1, 2, 0)

    h, w, _ = gt.shape
    pt_rgb = np.clip(np.rint(pt * 255.0), 0, 255).astype(np.uint8)
    neo_rgb = np.clip(np.rint(neo * 255.0), 0, 255).astype(np.uint8)

    err_pt = np.mean(np.abs(pt - gt), axis=-1) * 16.0
    err_neo = np.mean(np.abs(neo - gt), axis=-1) * 16.0
    hm_pt = _inferno_like_lut(err_pt)
    hm_neo = _inferno_like_lut(err_neo)

    gap = 12
    pad = 16
    bg = np.full((pad * 2 + h * 2 + gap, pad * 2 + w * 2 + gap, 3), 244, dtype=np.uint8)

    y0 = pad
    y1 = pad + h + gap
    x0 = pad
    x1 = pad + w + gap
    bg[y0 : y0 + h, x0 : x0 + w] = pt_rgb
    bg[y0 : y0 + h, x1 : x1 + w] = neo_rgb
    bg[y1 : y1 + h, x0 : x0 + w] = hm_pt
    bg[y1 : y1 + h, x1 : x1 + w] = hm_neo

    border_col = np.array([212, 212, 216], dtype=np.uint8)
    for py in (y0, y1):
        for px in (x0, x1):
            bg[py - 1, px - 1 : px + w + 1] = border_col
            bg[py + h, px - 1 : px + w + 1] = border_col
            bg[py - 1 : py + h + 1, px - 1] = border_col
            bg[py - 1 : py + h + 1, px + w] = border_col

    _write_png_rgb(out_png, bg)


def build_bench_overview_svg(out_svg: Path) -> None:
    """Clean editorial 3-panel horizontal latency comparison SVG (Kurnal palette)."""
    panels = [
        {
            "title": "RTX 5070 Ti Laptop (12 GB, Blackwell sm_120)",
            "subtitle": "1080p &amp; 4K s=0.5 · RIFE 4.22_lite · lower is faster (ms / interp frame)",
            "bars": [
                ("ComfyUI PyTorch FP16 (1080p)", 21.25, "baseline", "1.00×"),
                ("NeoRIFE v0.2 TRT+Graph (1080p)", 4.24, "neo", "4.83× vs ComfyUI"),
                ("TAS 3.2 -kernel (1080p, closed)*", 3.30, "closed", "closed-source"),
                ("TAS 3.2 default CLI (4K s=0.5)", 9.97, "closed", "FP32 >1080p"),
                ("NeoRIFE v0.2 TRT+Graph (4K s=0.5)", 4.99, "neo", "2.00× vs TAS 4K"),
            ],
            "max_val": 24.0,
        },
        {
            "title": "RTX 2060 Laptop (6 GB, Turing sm_75)",
            "subtitle": "1080p s=1.0 · adaptive 6 GB VRAM · TAS unsupported on sm_75",
            "bars": [
                ("vs-mlrt TRT FP16 (4.22_lite)", 180.03, "baseline", "1.00×"),
                ("NeoRIFE v0.2 TRT+Graph (4.22_lite)", 13.64, "neo", "13.20× vs vs-mlrt"),
                ("vs-mlrt TRT FP16 (4.26_heavy)", 213.94, "baseline", "1.00×"),
                ("NeoRIFE v0.2 TRT+Graph (4.26_heavy)", 20.36, "neo", "10.51× vs vs-mlrt"),
            ],
            "max_val": 230.0,
        },
        {
            "title": "Apple M3 MacBook Air (10-Core GPU, Fanless)",
            "subtitle": "Zero PyTorch · Zero MLX · Zero Xcode · 73 KB native Metal + MPSGraph",
            "bars": [
                ("PyTorch 2.16 MPS FP16 (4.22 1080p s=1.0)", 129.97, "baseline", "1.00×"),
                ("MLX + Metal Kernel (4.22 1080p s=1.0)", 94.87, "mid", "1.37× vs MPS"),
                ("NeoRIFE v0.2 Metal (4.22 1080p s=1.0)", 43.73, "apple", "2.97× vs MPS"),
                ("PyTorch 2.16 MPS FP16 (4.26 1080p s=0.5)", 83.79, "baseline", "1.00×"),
                ("NeoRIFE v0.2 Metal (4.26 1080p s=0.5)", 11.14, "apple", "7.52× (179.5 out-fps)"),
            ],
            "max_val": 145.0,
        },
    ]

    width = 960
    pad_x = 34
    label_w = 290
    bar_max_w = 430
    val_x = pad_x + label_w + bar_max_w + 16

    y_cursor = 20
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 700" width="{width}" height="700">',
        "<style>",
        "  .bg { fill: #FFFFFF; }",
        "  .card { fill: #FFFFFF; stroke: #E4E4E7; stroke-width: 1; rx: 7; }",
        "  .band { fill: #F4F4F5; }",
        "  .rule { stroke: #E4E4E7; stroke-width: 1; }",
        "  .h1 { font: 600 14.5px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #18181B; letter-spacing: -0.02em; }",
        "  .sub { font: 400 11.5px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #68656A; }",
        "  .lbl { font: 400 12px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #52525B; }",
        "  .lbl-strong { font: 600 12px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #18181B; }",
        "  .val { font: 500 11.5px 'SFMono-Regular', Consolas, 'Liberation Mono', monospace; fill: #52525B; }",
        "  .val-neo { font: 700 11.5px 'SFMono-Regular', Consolas, 'Liberation Mono', monospace; fill: #197960; }",
        "  .val-apple { font: 700 11.5px 'SFMono-Regular', Consolas, 'Liberation Mono', monospace; fill: #7B5949; }",
        "  .val-closed { font: 500 11.5px 'SFMono-Regular', Consolas, 'Liberation Mono', monospace; fill: #C0392B; }",
        "  .bar-base { fill: #D4D4D8; rx: 3; }",
        "  .bar-mid { fill: #A1A1AA; rx: 3; }",
        "  .bar-closed { fill: #C0392B; rx: 3; opacity: 0.78; }",
        "  .bar-apple { fill: #7B5949; rx: 3; }",
        "  .bar-neo { fill: #197960; rx: 3; }",
        "  .foot { font: 400 11px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #68656A; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="700"/>',
    ]

    for panel in panels:
        n_bars = len(panel["bars"])
        head_h = 56
        card_h = head_h + 16 + n_bars * 29 + 12
        parts.append(f'<rect class="card" x="16" y="{y_cursor}" width="{width - 32}" height="{card_h}"/>')
        parts.append(
            f'<path class="band" d="M 23 {y_cursor + 0.5} H {width - 23} Q {width - 16.5} {y_cursor + 0.5} {width - 16.5} {y_cursor + 7} V {y_cursor + head_h} H 16.5 V {y_cursor + 7} Q 16.5 {y_cursor + 0.5} 23 {y_cursor + 0.5} Z"/>'
        )
        parts.append(f'<line class="rule" x1="16" y1="{y_cursor + head_h}" x2="{width - 16}" y2="{y_cursor + head_h}"/>')
        parts.append(f'<text class="h1" x="{pad_x}" y="{y_cursor + 25}">{panel["title"]}</text>')
        parts.append(f'<text class="sub" x="{pad_x}" y="{y_cursor + 43}">{panel["subtitle"]}</text>')

        by = y_cursor + head_h + 18
        for name, ms, kind, note in panel["bars"]:
            bw = max(6.0, (ms / panel["max_val"]) * bar_max_w)
            lbl_cls = "lbl-strong" if kind in ("neo", "apple") else "lbl"
            val_cls = {
                "neo": "val-neo",
                "apple": "val-apple",
                "closed": "val-closed",
            }.get(kind, "val")
            bar_cls = {
                "neo": "bar-neo",
                "apple": "bar-apple",
                "baseline": "bar-base",
                "mid": "bar-mid",
                "closed": "bar-closed",
            }[kind]
            parts.append(f'<text class="{lbl_cls}" x="{pad_x}" y="{by + 11}">{name}</text>')
            parts.append(f'<rect fill="#F4F4F5" x="{pad_x + label_w}" y="{by + 2}" width="{bar_max_w}" height="10" rx="3"/>')
            parts.append(f'<rect class="{bar_cls}" x="{pad_x + label_w}" y="{by + 2}" width="{bw:.1f}" height="10"/>')
            parts.append(f'<text class="{val_cls}" x="{val_x}" y="{by + 11}">{ms:.2f} ms · {note}</text>')
            by += 29

        y_cursor += card_h + 16

    parts.append(
        f'<text class="foot" x="20" y="{y_cursor + 6}">* TAS 3.2 -kernel is proprietary (closed-source, sm_80+ only); included for transparent boundary comparison. All numbers measured on real hardware.</text>'
    )
    parts.append("</svg>")
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def build_pareto_svg(out_svg: Path) -> None:
    """Clean editorial Pareto frontier model-selection guide (Kurnal palette)."""
    width, height = 960, 296
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
<style>
  .bg {{ fill: #FFFFFF; }}
  .card {{ fill: #FFFFFF; stroke: #E4E4E7; stroke-width: 1; rx: 7; }}
  .card-rec {{ fill: #FAF4F0; stroke: #8E6852; stroke-width: 1.5; rx: 7; }}
  .title {{ font: 600 16px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #18181B; letter-spacing: -0.025em; }}
  .sub {{ font: 400 12px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #68656A; }}
  .tier {{ font: 600 10.5px 'SFMono-Regular', Consolas, monospace; fill: #68656A; letter-spacing: 0.14em; }}
  .tier-rec {{ font: 700 10.5px 'SFMono-Regular', Consolas, monospace; fill: #7B5949; letter-spacing: 0.14em; }}
  .model {{ font: 700 19px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #18181B; letter-spacing: -0.03em; }}
  .model-rec {{ font: 700 19px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #7B5949; letter-spacing: -0.03em; }}
  .desc {{ font: 400 12px Inter, 'Noto Sans SC', system-ui, sans-serif; fill: #52525B; }}
  .stat {{ font: 500 11.5px 'SFMono-Regular', Consolas, monospace; fill: #18181B; }}
  .stat-k {{ fill: #68656A; }}
  .line {{ stroke: #E4E4E7; stroke-width: 1; }}
  .line-rec {{ stroke: #D8C5B8; stroke-width: 1; }}
</style>
<rect class="bg" width="{width}" height="{height}"/>
<text class="title" x="18" y="28">RIFE v4.13 → v4.26 Pareto Frontier Tiers</text>
<text class="sub" x="18" y="47">Empirical speed-vs-quality sweep across Practical-RIFE v4.13–v4.26 identifies three dominant operating points.</text>

<!-- Tier 1 -->
<rect class="card" x="18" y="66" width="296" height="212"/>
<text class="tier" x="38" y="92">TIER 1 · SPEED PRIORITY</text>
<text class="model" x="38" y="120">4.17_lite</text>
<text class="desc" x="38" y="142">4-block · c_enc=4 · c_feat=0</text>
<text class="desc" x="38" y="160">Smallest engine &amp; lowest VRAM footprint</text>
<line class="line" x1="38" y1="176" x2="294" y2="176"/>
<text class="stat" x="38" y="198"><tspan class="stat-k">5070 Ti 1080p: </tspan>4.46 ms (448.7 fps)</text>
<text class="stat" x="38" y="218"><tspan class="stat-k">2060 6G 1080p: </tspan>14.03 ms (142.6 fps)</text>
<text class="stat" x="38" y="238"><tspan class="stat-k">Best for:      </tspan>4K / low-VRAM batch</text>
<text class="stat" x="38" y="258"><tspan class="stat-k">Engine size:   </tspan>6.3 MB (sm_75)</text>

<!-- Tier 2 (Recommended) -->
<rect class="card-rec" x="332" y="66" width="296" height="212"/>
<text class="tier-rec" x="352" y="92">TIER 2 · PARETO SWEET SPOT ★</text>
<text class="model-rec" x="352" y="120">4.22_lite / 4.26</text>
<text class="desc" x="352" y="142">4-block (4.22_lite) or 5-block (4.26)</text>
<text class="desc" x="352" y="160">Best quality-per-millisecond balance</text>
<line class="line-rec" x1="352" y1="176" x2="608" y2="176"/>
<text class="stat" x="352" y="198"><tspan class="stat-k">5070 Ti 1080p: </tspan>4.24 ms (471.7 fps)</text>
<text class="stat" x="352" y="218"><tspan class="stat-k">2060 6G 1080p: </tspan>13.64 ms (146.7 fps)</text>
<text class="stat" x="352" y="238"><tspan class="stat-k">M3 Air 1080p:  </tspan>11.1–12.5 ms (s=0.5)</text>
<text class="stat" x="352" y="258"><tspan class="stat-k">Best for:      </tspan>Default for 90% workloads</text>

<!-- Tier 3 -->
<rect class="card" x="646" y="66" width="296" height="212"/>
<text class="tier" x="666" y="92">TIER 3 · QUALITY CEILING</text>
<text class="model" x="666" y="120">4.26_heavy</text>
<text class="desc" x="666" y="142">5-block · c_enc=16 · c_feat=8</text>
<text class="desc" x="666" y="160">Richest motion detail &amp; complex scenes</text>
<line class="line" x1="666" y1="176" x2="922" y2="176"/>
<text class="stat" x="666" y="198"><tspan class="stat-k">5070 Ti 1080p: </tspan>7.39 ms (270.8 fps)</text>
<text class="stat" x="666" y="218"><tspan class="stat-k">2060 6G 1080p: </tspan>20.36 ms (98.2 fps)</text>
<text class="stat" x="666" y="238"><tspan class="stat-k">M3 Air 1080p:  </tspan>15.62 ms (s=0.5)</text>
<text class="stat" x="666" y="258"><tspan class="stat-k">Best for:      </tspan>Anime / fast-motion master</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    build_bench_overview_svg(ASSETS_DIR / "bench_overview.svg")
    build_pareto_svg(ASSETS_DIR / "pareto_tiers.svg")
    crops = Path(
        r"C:\Users\Castle25\.gemini\antigravity\brain\8a7cd5bc-d03a-491f-9ceb-ac49aa9bad95\scratch\slowpan_crops.npz"
    )
    try:
        has_crops = crops.is_file()
    except OSError:
        has_crops = False
    if has_crops:
        build_slowpan_png(crops, ASSETS_DIR / "slowpan_comparison.png")
        print("Generated slowpan_comparison.png")
    print("Generated bench_overview.svg and pareto_tiers.svg")
