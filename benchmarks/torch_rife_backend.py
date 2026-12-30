"""Pure PyTorch FP16 RIFE baseline ("ComfyUI Practical-RIFE" reference path).

The module graph mirrors the official Practical-RIFE ``IFNet_HDv3.py`` released
with each checkpoint (MIT).  Instead of hard-coding one class per version, the
builder reads shapes straight from the state dict:

* encoder variants
    - ``encode.0/1``                       : 4.7 / 4.8.1 / 4.9
    - ``encode.0/2/4/6`` (Conv+ReLU x3)    : 4.13_lite
    - ``encode.cnn0..3`` (Head)            : 4.15_lite .. 4.26_heavy
* per-block ``conv0`` / ``convblock`` / ``lastconv`` widths from tensor shapes
* the 4-block (no feature feedback) and 5-block (feature feedback) IFNet loops
* the official padding rule ``ceil(H/128)*128 x ceil(W/128)*128`` with zero pad
  and crop back to the original resolution.

Everything runs in FP16 on CUDA (inputs / weights / gridSample coordinates), as
the PyTorch FP16 baseline of the benchmark.  No NeoRIFE code is used for the
forward pass; only its checkpoint reader (pure numpy) is reused to load weights.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- ops
_WARP_GRID_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp (official warplayer.py semantics; FP32 grid to avoid FP16 coord quantization at 2K/4K)."""
    _, _, h, w = x.shape
    dtype = x.dtype
    key = (h, w, str(x.device))
    cached = _WARP_GRID_CACHE.get(key)
    if cached is None:
        horiz = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=torch.float32).view(1, 1, 1, w)
        vert = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=torch.float32).view(1, 1, h, 1)
        _WARP_GRID_CACHE[key] = (horiz, vert)
    else:
        horiz, vert = cached
    flow_f = flow.float()
    dx = flow_f[:, 0:1] / ((w - 1.0) / 2.0)
    dy = flow_f[:, 1:2] / ((h - 1.0) / 2.0)
    grid = torch.cat([horiz + dx, vert + dy], 1).permute(0, 2, 3, 1)
    return F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=True).to(dtype)


def _conv(in_planes: int, out_planes: int, k: int = 3, s: int = 1, p: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=k, stride=s, padding=p, bias=True),
        nn.LeakyReLU(0.2, True),
    )


class ResConv(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class Head(nn.Module):
    """4.15+ feature encoder (encode.cnn0..cnn3)."""

    def __init__(self, c_mid: int, c_enc: int):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, c_mid, 3, 2, 1)
        self.cnn1 = nn.Conv2d(c_mid, c_mid, 3, 1, 1)
        self.cnn2 = nn.Conv2d(c_mid, c_mid, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(c_mid, c_enc, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x0 = self.cnn0(x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        return self.cnn3(x)


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int, n_convblocks: int, last_out4: int, feat: bool):
        super().__init__()
        self.feat = feat
        self.conv0 = nn.Sequential(_conv(in_planes, c // 2, 3, 2, 1), _conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(n_convblocks)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, last_out4, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1):
        if scale != 1:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            if scale != 1:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = self.lastconv(feat)
        if scale != 1:
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        flow = tmp[:, :4] * scale
        mask = tmp[:, 4:5]
        if self.feat:
            return flow, mask, tmp[:, 5:]
        return flow, mask


class IFNet(nn.Module):
    def __init__(self, sd: dict[str, np.ndarray]):
        super().__init__()
        keys = set(sd)

        # ---- encoder
        if "encode.cnn0.weight" in keys:
            c_mid = int(sd["encode.cnn0.weight"].shape[0])
            c_enc = int(sd["encode.cnn3.weight"].shape[1])
            self.encode = Head(c_mid, c_enc)
            self.encode_kind = "head"
        elif "encode.6.weight" in keys:
            # 4.13_lite: Conv(3->c0) ReLU Conv(c0->c0) ReLU Conv(c0->c0) ReLU ConvT(c0->4)
            c0 = int(sd["encode.0.weight"].shape[0])
            c_enc = int(sd["encode.6.weight"].shape[1])
            self.encode = nn.Sequential(
                nn.Conv2d(3, c0, 3, 2, 1), nn.LeakyReLU(0.2, True),
                nn.Conv2d(c0, c0, 3, 1, 1), nn.LeakyReLU(0.2, True),
                nn.Conv2d(c0, c0, 3, 1, 1), nn.LeakyReLU(0.2, True),
                nn.ConvTranspose2d(c0, c_enc, 4, 2, 1),
            )
            self.encode_kind = "seq6"
        elif "encode.1.weight" in keys:
            c0 = int(sd["encode.0.weight"].shape[0])
            c_enc = int(sd["encode.1.weight"].shape[1])
            self.encode = nn.Sequential(nn.Conv2d(3, c0, 3, 2, 1), nn.ConvTranspose2d(c0, c_enc, 4, 2, 1))
            self.encode_kind = "seq2"
        else:
            raise ValueError("unrecognized encoder layout")

        # ---- block count & per-block dimensions
        idxs = sorted(
            int(m.group(1))
            for k in keys
            if (m := re.fullmatch(r"block(\d+)\.lastconv\.0\.weight", k))
        )
        assert idxs == list(range(len(idxs))), idxs
        self.n_blocks = len(idxs)
        self.c_enc = c_enc
        self.scales = [float(2 ** (self.n_blocks - 1 - i)) for i in range(self.n_blocks)]

        b1_in = int(sd["block1.conv0.0.0.weight"].shape[1])
        c_feat = b1_in - (12 + 2 * c_enc)
        self.c_feat = c_feat
        self.feat = c_feat > 0

        for i in range(self.n_blocks):
            in_planes = int(sd[f"block{i}.conv0.0.0.weight"].shape[1])
            c = int(sd[f"block{i}.convblock.0.conv.weight"].shape[0])
            ncb = sum(1 for k in keys if k.startswith(f"block{i}.convblock.") and k.endswith(".conv.weight"))
            last_out4 = int(sd[f"block{i}.lastconv.0.weight"].shape[1])
            # Register as ``block0``, ``block1``, ... to match the official state-dict keys.
            setattr(self, f"block{i}", IFBlock(in_planes, c, ncb, last_out4, self.feat))

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, timestep: float = 0.5, scale: float = 1.0) -> torch.Tensor:
        eff_scales = [s / float(scale) for s in self.scales]
        f0 = self.encode(img0[:, :3])
        f1 = self.encode(img1[:, :3])
        t = torch.full((img0.shape[0], 1, img0.shape[2], img0.shape[3]), timestep,
                       device=img0.device, dtype=img0.dtype)
        flow = None
        mask = None
        warped0, warped1 = img0, img1
        feat = None
        for i in range(self.n_blocks):
            block = getattr(self, f"block{i}")
            if flow is None:
                if self.feat:
                    flow, mask, feat = block(torch.cat((img0[:, :3], img1[:, :3], f0, f1, t), 1), None, eff_scales[i])
                else:
                    flow, mask = block(torch.cat((img0[:, :3], img1[:, :3], f0, f1, t), 1), None, eff_scales[i])
            else:
                wf0 = warp(f0, flow[:, :2])
                wf1 = warp(f1, flow[:, 2:4])
                if self.feat:
                    fd, m0, feat = block(
                        torch.cat((warped0[:, :3], warped1[:, :3], wf0, wf1, t, mask, feat), 1),
                        flow, eff_scales[i])
                else:
                    fd, m0 = block(
                        torch.cat((warped0[:, :3], warped1[:, :3], wf0, wf1, t, mask), 1),
                        flow, eff_scales[i])
                mask = m0
                flow = flow + fd
            warped0 = warp(img0, flow[:, :2])
            warped1 = warp(img1, flow[:, 2:4])
        mask = torch.sigmoid(mask)
        return warped0 * mask + warped1 * (1 - mask)


class TorchRife:
    """Load a checkpoint into an FP16 CUDA IFNet; predict 1 intermediate frame."""

    def __init__(self, weight_path: str | Path, device: str = "cuda", dtype=torch.float16,
                 compile_model: bool = False):
        from neo_rife.weights import load_pth_state_dict, load_safetensors_state_dict

        path = Path(weight_path)
        if path.suffix.lower() == ".safetensors":
            sd = load_safetensors_state_dict(path)
        else:
            sd = load_pth_state_dict(path)
        self.device = torch.device(device)
        self.dtype = dtype
        net = IFNet(sd)
        # Training-only tensors (``teacher.*`` / ``caltime.*``) are not used for inference.
        own = net.state_dict()
        filtered = {k: v for k, v in sd.items() if k in own}
        missing = [k for k in own if k not in filtered]
        assert not missing, f"missing keys: {missing[:8]}"
        self.skipped_keys = sorted(set(sd) - set(filtered))
        net.load_state_dict(
            {k: torch.from_numpy(np.array(v, dtype=np.float32, copy=True)) for k, v in filtered.items()},
            strict=True,
        )
        self.net = net.eval().to(device=self.device, dtype=dtype)
        self.compile_model = compile_model

    @torch.inference_mode()
    def interpolate(self, img0: torch.Tensor, img1: torch.Tensor, timestep: float = 0.5, scale: float = 1.0) -> torch.Tensor:
        """img0/img1: (1,3,H,W) float tensor in [0,1]; returns (1,3,H,W)."""
        h, w = img0.shape[2], img0.shape[3]
        pad_unit = max(128, int(round(128.0 / float(scale))))
        ph = ((h - 1) // pad_unit + 1) * pad_unit
        pw = ((w - 1) // pad_unit + 1) * pad_unit
        x0 = F.pad(img0, (0, pw - w, 0, ph - h))
        x1 = F.pad(img1, (0, pw - w, 0, ph - h))
        out = self.net(x0, x1, timestep, scale=scale)
        return out[:, :, :h, :w]
