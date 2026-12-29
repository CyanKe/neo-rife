"""Model architecture specifications and resolution algebra for NeoRIFE.

Zero heavy dependencies — pure Python stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping, Any

__all__ = [
    "RifeSpec",
    "MODEL_SPECS",
    "SCALE_PRESETS",
    "MIN_SCALE",
    "MAX_SCALE",
    "AUTO_4K_AREA",
    "MIN_WORK_DIM",
    "MAX_WORK_LONG",
    "MAX_WORK_SHORT",
    "spec_for",
    "infer_spec_from_state_dict",
    "normalize_scale",
    "resolve_scale",
    "compute_pad_dims",
    "compute_work_dims",
]

SCALE_PRESETS: tuple[str, ...] = ("auto", "1.0", "0.75", "0.5", "0.25")
MIN_SCALE = 0.25
MAX_SCALE = 1.0
# Pixel-area threshold (strictly symmetric between landscape and portrait):
# >= 3200x1800 automatically selects scale=0.5; <= 2K selects scale=1.0.
AUTO_4K_AREA = 3200 * 1800

MIN_WORK_DIM = 128
MAX_WORK_LONG = 4096
MAX_WORK_SHORT = 2304


@dataclass(frozen=True)
class RifeSpec:
    """Structural specification of a Practical-RIFE v4.x architecture."""

    name: str
    c_enc: int
    c_feat: int
    scales: tuple[int, ...]
    modulo: int
    prune_all_blocks: bool = False
    c_mid: int = 16
    n_convblocks: int = 8
    activation: str = "leaky_relu"
    leaky_alpha: float = 0.2
    encode_kind: str = "head"  # "head" (4-layer cnn0..3) or "seq2" (4.7-4.9 2-layer encode.0->1)

    @property
    def n_blocks(self) -> int:
        return len(self.scales)

    @property
    def roles(self) -> tuple[str, ...]:
        return ("enc",) + tuple(f"b{i}" for i in range(self.n_blocks))

    @property
    def b0_in_channels(self) -> int:
        # [img0(3), img1(3), f0(c_enc), f1(c_enc), t(1)]
        return 6 + 2 * self.c_enc + 1

    @property
    def b_mid_in_channels(self) -> int:
        # [w_img0(3), w_img1(3), w_f0(c_enc), w_f1(c_enc), t(1), mask(1), feat(c_feat), flow(4)]
        return 12 + 2 * self.c_enc + self.c_feat

    def block_in_channels(self, idx: int) -> int:
        return self.b0_in_channels if idx == 0 else self.b_mid_in_channels

    def block_uses_nhwc_input(self, idx: int) -> bool:
        """Use 8-aligned NHWC input on full-res wide blocks (>32 ch) where TRT NCHW Move thrashes TLB."""
        return self.scales[idx] == 1 and self.block_in_channels(idx) > 32

    def block_in_channels_padded(self, idx: int) -> int:
        """Effective block input channel count (8-aligned when NHWC, exact when NCHW)."""
        c = self.block_in_channels(idx)
        return ((c + 7) // 8) * 8 if self.block_uses_nhwc_input(idx) else c

    def should_prune_block(self, idx: int) -> bool:
        """Whether dead output channels of block ``idx`` are pruned to 5 (df[4] + mask[1])."""
        return self.prune_all_blocks or (self.c_feat == 0) or (idx == self.n_blocks - 1)

    def block_out_channels(self, idx: int) -> int:
        return 5 if self.should_prune_block(idx) else (5 + self.c_feat)


MODEL_SPECS: dict[str, RifeSpec] = {
    "4.7": RifeSpec(
        name="4.7",
        c_enc=4,
        c_feat=0,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=True,
        encode_kind="seq2",
    ),
    "4.8.1": RifeSpec(
        name="4.8.1",
        c_enc=4,
        c_feat=0,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=True,
        encode_kind="seq2",
    ),
    "4.9": RifeSpec(
        name="4.9",
        c_enc=4,
        c_feat=0,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=True,
        encode_kind="seq2",
    ),
    "4.13_lite": RifeSpec(
        name="4.13_lite",
        c_enc=4,
        c_feat=0,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=True,
    ),
    "4.15_lite": RifeSpec(
        name="4.15_lite",
        c_enc=4,
        c_feat=0,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=True,
    ),
    "4.17_lite": RifeSpec(
        name="4.17_lite",
        c_enc=4,
        c_feat=0,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=True,
    ),
    "4.22_lite": RifeSpec(
        name="4.22_lite",
        c_enc=4,
        c_feat=8,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=False,
    ),
    "4.22": RifeSpec(
        name="4.22",
        c_enc=8,
        c_feat=8,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=False,
    ),
    "4.25_lite": RifeSpec(
        name="4.25_lite",
        c_enc=4,
        c_feat=8,
        scales=(8, 4, 2, 1),
        modulo=32,
        prune_all_blocks=False,
    ),
    "4.25": RifeSpec(
        name="4.25",
        c_enc=4,
        c_feat=8,
        scales=(16, 8, 4, 2, 1),
        modulo=64,
        prune_all_blocks=False,
    ),
    "4.25_heavy": RifeSpec(
        name="4.25_heavy",
        c_enc=16,
        c_feat=8,
        scales=(16, 8, 4, 2, 1),
        modulo=64,
        prune_all_blocks=False,
    ),
    "4.26": RifeSpec(
        name="4.26",
        c_enc=4,
        c_feat=8,
        scales=(16, 8, 4, 2, 1),
        modulo=64,
        prune_all_blocks=False,
    ),
    "4.26_heavy": RifeSpec(
        name="4.26_heavy",
        c_enc=16,
        c_feat=8,
        scales=(16, 8, 4, 2, 1),
        modulo=64,
        prune_all_blocks=False,
    ),
}

_ALIASES: dict[str, str] = {
    "rife47": "4.7",
    "rife_v4.7": "4.7",
    "47": "4.7",
    "rife48": "4.8.1",
    "rife481": "4.8.1",
    "4.8": "4.8.1",
    "rife_v4.8": "4.8.1",
    "rife_v4.8.1": "4.8.1",
    "48": "4.8.1",
    "rife49": "4.9",
    "rife_v4.9": "4.9",
    "49": "4.9",
    "rife413_lite": "4.13_lite",
    "rife_v4.13_lite": "4.13_lite",
    "413_lite": "4.13_lite",
    "rife415_lite": "4.15_lite",
    "rife_v4.15_lite": "4.15_lite",
    "415_lite": "4.15_lite",
    "rife417_lite": "4.17_lite",
    "rife_v4.17_lite": "4.17_lite",
    "417_lite": "4.17_lite",
    "rife422_lite": "4.22_lite",
    "rife_v4.22_lite": "4.22_lite",
    "422_lite": "4.22_lite",
    "rife422": "4.22",
    "rife_v4.22": "4.22",
    "422": "4.22",
    "rife425_lite": "4.25_lite",
    "rife_v4.25_lite": "4.25_lite",
    "425_lite": "4.25_lite",
    "rife425": "4.25",
    "rife_v4.25": "4.25",
    "425": "4.25",
    "rife425_heavy": "4.25_heavy",
    "rife_v4.25_heavy": "4.25_heavy",
    "425_heavy": "4.25_heavy",
    "rife426": "4.26",
    "rife_v4.26": "4.26",
    "426": "4.26",
    "rife426_heavy": "4.26_heavy",
    "rife_v4.26_heavy": "4.26_heavy",
    "426_heavy": "4.26_heavy",
}


def spec_for(model: str | RifeSpec) -> RifeSpec:
    """Resolve a preset model name (or alias) to a :class:`RifeSpec`."""
    if isinstance(model, RifeSpec):
        return model
    key = str(model).strip().lower()
    if key in MODEL_SPECS:
        return MODEL_SPECS[key]
    if key in _ALIASES:
        return MODEL_SPECS[_ALIASES[key]]
    raise KeyError(
        f"Unknown RIFE model preset {model!r}. "
        f"Known presets: {', '.join(MODEL_SPECS.keys())}"
    )


def infer_spec_from_state_dict(
    state_dict: Mapping[str, Any],
    name: str = "custom",
) -> RifeSpec:
    """Automatically infer a :class:`RifeSpec` directly from a RIFE ``state_dict``."""
    keys = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }

    if "encode.cnn3.bias" in keys:
        encode_kind = "head"
        c_enc = int(keys["encode.cnn3.bias"].shape[0])
        c_mid = int(keys["encode.cnn0.weight"].shape[0]) if "encode.cnn0.weight" in keys else 16
    elif "encode.6.bias" in keys:
        # RIFE 4.13_lite: nn.Sequential(Conv, LReLU, Conv, LReLU, Conv, LReLU, ConvT)
        encode_kind = "head"
        c_enc = int(keys["encode.6.bias"].shape[0])
        c_mid = int(keys["encode.0.weight"].shape[0]) if "encode.0.weight" in keys else 16
    elif "encode.1.bias" in keys and "encode.0.weight" in keys:
        # RIFE 4.7 / 4.8.1 / 4.9: nn.Sequential(Conv(3->c0, s=2), ConvTranspose(c0->c_enc, s=2))
        encode_kind = "seq2"
        c_enc = int(keys["encode.1.bias"].shape[0])
        c_mid = int(keys["encode.0.weight"].shape[0])
    else:
        raise ValueError(
            "Missing supported encoder keys ('encode.cnn3.bias', 'encode.6.bias', or 'encode.1.bias') "
            "in state_dict — not a supported RIFE v4 model."
        )

    block_ids = sorted(
        int(m.group(1))
        for k in keys
        if (m := re.fullmatch(r"block(\d+)\.lastconv\.0\.weight", k))
    )
    if not block_ids:
        raise ValueError("No 'block{k}.lastconv.0.weight' tensors found in state_dict.")
    n_blocks = len(block_ids)
    if block_ids != list(range(n_blocks)):
        raise ValueError(f"Non-contiguous RIFE block indices found: {block_ids}")

    b0_key = "block0.conv0.0.0.weight"
    if b0_key not in keys:
        raise ValueError(f"Missing '{b0_key}' in state_dict.")
    b0_in = int(keys[b0_key].shape[1])
    expected_b0_in = 6 + 2 * c_enc + 1
    if b0_in != expected_b0_in:
        raise ValueError(
            f"Unexpected block0 input channels: got {b0_in}, expected {expected_b0_in} "
            f"for c_enc={c_enc}."
        )

    b1_key = "block1.conv0.0.0.weight"
    if b1_key in keys:
        b1_in = int(keys[b1_key].shape[1])
        c_feat = b1_in - (12 + 2 * c_enc)
        if c_feat < 0:
            raise ValueError(
                f"Invalid block1 input channels {b1_in} for c_enc={c_enc} (c_feat={c_feat})."
            )
    else:
        c_feat = 0

    convblock_ids = sorted(
        int(m.group(1))
        for k in keys
        if (m := re.fullmatch(r"block0\.convblock\.(\d+)\.conv\.weight", k))
    )
    n_convblocks = len(convblock_ids) if convblock_ids else 8

    # Detect PRelu (RIFE 4.15/4.16) vs LeakyRelu(0.2) (RIFE 4.17+)
    has_prelu = any(
        k in keys
        for k in (
            "encode.cnn0.1.weight",
            "encode.relu.weight",
            "block0.conv0.0.1.weight",
            "block0.convblock.0.relu.weight",
        )
    )
    activation = "prelu" if has_prelu else "leaky_relu"

    scales = tuple(2 ** (n_blocks - 1 - i) for i in range(n_blocks))
    modulo = 32 if n_blocks <= 4 else 64
    return RifeSpec(
        name=name,
        c_enc=c_enc,
        c_feat=c_feat,
        scales=scales,
        modulo=modulo,
        prune_all_blocks=(c_feat == 0),
        c_mid=c_mid,
        n_convblocks=n_convblocks,
        activation=activation,
        leaky_alpha=0.2,
        encode_kind=encode_kind,
    )


def normalize_scale(value: str | float | int | None) -> str:
    """Normalize a scale argument to ``'auto'`` or a clamped string in ``[0.25, 1.0]``."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        s = value.strip().lower()
        if not s or s == "auto":
            return "auto"
        try:
            num = float(s)
        except ValueError:
            return "auto"
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return "auto"
    if not math.isfinite(num):
        return "1.0"
    num = max(MIN_SCALE, min(MAX_SCALE, num))
    for preset in (1.0, 0.75, 0.5, 0.25):
        if abs(num - preset) < 1e-6:
            return str(preset)
    return f"{num:.3f}".rstrip("0").rstrip(".")


def resolve_scale(
    width: int,
    height: int,
    scale: str | float | int | None = "auto",
) -> float:
    """Resolve effective flow scale for ``(width, height)`` (symmetric W/H)."""
    norm = normalize_scale(scale)
    if norm == "auto":
        w, h = int(width), int(height)
        if w > 0 and h > 0 and w * h >= AUTO_4K_AREA:
            return 0.5
        return 1.0
    return float(norm)


def compute_pad_dims(width: int, height: int, modulo: int) -> tuple[int, int]:
    """Round ``(width, height)`` up to multiples of ``modulo``."""
    w = max(1, int(width))
    h = max(1, int(height))
    mod = max(1, int(modulo))
    return ((w + mod - 1) // mod) * mod, ((h + mod - 1) // mod) * mod


def compute_work_dims(
    width: int,
    height: int,
    scale: str | float | int | None = "auto",
    model: str | RifeSpec = "4.22_lite",
) -> tuple[int, int]:
    """Compute aligned internal optical-flow working dimensions ``(w_f, h_f)``.

    Invariants:
    1. ``w_f % mod == 0`` and ``h_f % mod == 0`` (32 for 4-block, 64 for 5-block).
    2. Within dual-profile engine bounds (landscape <= 4096x2304, portrait <= 2304x4096,
       square <= 2304x2304) and >= 128 on both axes.
    3. Strictly transpose-symmetric: ``compute_work_dims(h, w, s, m) == (h_f, w_f)``.
    4. Exact identity when ``scale == 1.0`` and padded dims fit within profile bounds.
    """
    spec = spec_for(model)
    mod = spec.modulo
    lo = ((MIN_WORK_DIM + mod - 1) // mod) * mod

    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        return (1920, 1088)

    w_pad, h_pad = compute_pad_dims(w, h, mod)
    s = resolve_scale(w, h, scale)

    if w_pad > h_pad:
        cap_w = (MAX_WORK_LONG // mod) * mod
        cap_h = (MAX_WORK_SHORT // mod) * mod
    elif h_pad > w_pad:
        cap_w = (MAX_WORK_SHORT // mod) * mod
        cap_h = (MAX_WORK_LONG // mod) * mod
    else:
        cap_w = cap_h = (MAX_WORK_SHORT // mod) * mod

    def _axis(pad_dim: int, cap_dim: int) -> int:
        raw = int(round((pad_dim * s) / mod)) * mod
        upper = max(lo, min(pad_dim, cap_dim))
        return max(lo, min(upper, raw))

    return _axis(w_pad, cap_w), _axis(h_pad, cap_h)
