"""Offline unit tests for NeonRIFE (zero GPU required)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import struct
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neon_rife.backends import create_backend
from neon_rife.spec import (
    MODEL_SPECS,
    compute_pad_dims,
    compute_work_dims,
    infer_spec_from_state_dict,
    spec_for,
)
from neon_rife.weights import (
    _ct4x4_s2_p1_to_conv3x3_d2s_weights,
    fold_mul_into_conv,
    load_pth_state_dict,
    load_safetensors_state_dict,
    load_weights_to_split_onnx,
    rewrite_conv_transpose_to_conv_d2s,
)

def _resolve_weights_dir() -> Path:
    env = os.environ.get("NEON_RIFE_TEST_WEIGHTS_DIR") or os.environ.get("NEO_RIFE_TEST_WEIGHTS_DIR")
    if env:
        return Path(env)
    local = REPO_ROOT / "weights"
    if local.is_dir():
        return local
    return Path.home() / ".cache" / "neon_rife" / "test_weights"


WEIGHTS_DIR = _resolve_weights_dir()


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header = {}
    chunks = []
    offset = 0
    for name, (dtype_tag, arr) in tensors.items():
        if dtype_tag == "F32":
            raw = np.asarray(arr, dtype="<f4").tobytes()
        elif dtype_tag == "F16":
            raw = np.asarray(arr, dtype="<f2").tobytes()
        elif dtype_tag == "BF16":
            u32 = np.asarray(arr, dtype="<f4").view(np.uint32)
            raw = (u32 >> np.uint32(16)).astype("<u2").tobytes()
        else:
            raise ValueError(dtype_tag)
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def _conv2d_ref(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 1) -> np.ndarray:
    n, cin, h, ww = x.shape
    cout, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (ww + 2 * pad - kw) // stride + 1
    out = np.zeros((n, cout, oh, ow), dtype=np.float32)
    for oy in range(oh):
        for ox in range(ow):
            patch = xp[:, :, oy * stride : oy * stride + kh, ox * stride : ox * stride + kw]
            out[:, :, oy, ox] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


def _conv_transpose2d_ref(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 2, pad: int = 1) -> np.ndarray:
    n, cin, h, ww = x.shape
    _, cout, kh, kw = w.shape
    oh = (h - 1) * stride - 2 * pad + kh
    ow = (ww - 1) * stride - 2 * pad + kw
    out = np.zeros((n, cout, oh, ow), dtype=np.float32)
    for iy in range(h):
        for ix in range(ww):
            for ky in range(kh):
                oy = iy * stride - pad + ky
                if not (0 <= oy < oh):
                    continue
                for kx in range(kw):
                    ox = ix * stride - pad + kx
                    if not (0 <= ox < ow):
                        continue
                    out[:, :, oy, ox] += x[:, :, iy, ix] @ w[:, :, ky, kx]
    return out + b[None, :, None, None]


def _d2s_crd(x: np.ndarray, bs: int) -> np.ndarray:
    n, c, h, w = x.shape
    oc = c // (bs * bs)
    return x.reshape(n, oc, bs, bs, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, oc, h * bs, w * bs)


class TestSpecAlgebra(unittest.TestCase):
    def test_presets_and_aliases(self):
        for name in ("4.17_lite", "4.22_lite", "4.22", "4.25_lite", "4.25", "4.25_heavy", "4.26", "4.26_heavy"):
            self.assertIn(name, MODEL_SPECS)
            sp = spec_for(name)
            self.assertEqual(sp.n_blocks, len(sp.scales))
            self.assertEqual(sp.roles[0], "enc")
        self.assertEqual(spec_for("rife426").name, "4.26")
        self.assertEqual(spec_for("rife_v4.22_lite").name, "4.22_lite")

    def test_work_dims_invariants(self):
        for model in ("4.17_lite", "4.22_lite", "4.26", "4.26_heavy"):
            sp = spec_for(model)
            for (w, h) in [(1920, 1080), (1080, 1920), (3840, 2160), (2160, 3840), (832, 480), (748, 792), (1000, 1000), (127, 253)]:
                wf, hf = compute_work_dims(w, h, "auto", model)
                self.assertEqual(wf % sp.modulo, 0)
                self.assertEqual(hf % sp.modulo, 0)
                self.assertGreaterEqual(wf, 128)
                self.assertGreaterEqual(hf, 128)
                # Strict transpose symmetry
                wf_t, hf_t = compute_work_dims(h, w, "auto", model)
                self.assertEqual((wf_t, hf_t), (hf, wf))
            wp, hp = compute_pad_dims(1920, 1080, sp.modulo)
            self.assertEqual(wp % sp.modulo, 0)
            self.assertEqual(hp % sp.modulo, 0)
            self.assertGreaterEqual(wp, 1920)
            self.assertGreaterEqual(hp, 1080)

    def test_4k_auto_scale(self):
        self.assertEqual(compute_work_dims(3840, 2160, "auto", "4.22_lite"), (1920, 1088))
        self.assertEqual(compute_work_dims(1920, 1080, "auto", "4.22_lite"), (1920, 1088))
        self.assertEqual(compute_work_dims(1920, 1080, "auto", "4.26"), (1920, 1088))

    def test_metal_backend_platform_guard(self):
        if sys.platform == "darwin":
            with self.assertRaises((FileNotFoundError, ValueError)):
                create_backend(__file__, backend="metal")
        else:
            with self.assertRaises(RuntimeError) as ctx:
                create_backend(__file__, backend="metal")
            self.assertIn("macOS", str(ctx.exception))


class TestWeightsAndRewrites(unittest.TestCase):
    def test_restricted_unpickler_rejects_malicious_global(self):
        buf = io.BytesIO()
        # Craft a pickle referencing os.system
        payload = b"cos\nsystem\n(S'echo pwned'\ntR."
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("evil/data.pkl", payload)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "evil.pth"
            p.write_bytes(buf.getvalue())
            with self.assertRaises(pickle.UnpicklingError):
                load_pth_state_dict(p)

    def test_safetensors_reader_f32_f16_bf16(self):
        rng = np.random.default_rng(42)
        a_f32 = rng.standard_normal((4, 3, 3)).astype(np.float32)
        a_f16 = rng.standard_normal((8,)).astype(np.float16).astype(np.float32)
        a_bf16 = np.array([1.0, -2.5, 0.25, 3.0], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.safetensors"
            _write_safetensors(
                p,
                {
                    "module.enc.w": ("F32", a_f32),
                    "module.enc.b": ("F16", a_f16),
                    "enc.bf": ("BF16", a_bf16),
                },
            )
            sd = load_safetensors_state_dict(p)
        self.assertIn("enc.w", sd)  # module. prefix stripped
        self.assertIn("enc.b", sd)
        self.assertIn("enc.bf", sd)
        np.testing.assert_allclose(sd["enc.w"], a_f32, atol=1e-7)
        np.testing.assert_allclose(sd["enc.b"], a_f16, atol=1e-4)
        np.testing.assert_allclose(sd["enc.bf"], a_bf16, atol=1e-6)

    def test_fold_mul_into_conv_equivalence(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((1, 4, 6, 6)).astype(np.float32)
        w = rng.standard_normal((5, 4, 3, 3)).astype(np.float32)
        b = rng.standard_normal((5,)).astype(np.float32)
        beta = rng.standard_normal((1, 5, 1, 1)).astype(np.float32)

        y_ref = _conv2d_ref(x, w, b, stride=1, pad=1) * beta

        conv = helper.make_node("Conv", ["x", "w", "b"], ["c_out"], name="c0", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
        mul = helper.make_node("Mul", ["c_out", "beta"], ["y"], name="m0")
        nodes, arrays = fold_mul_into_conv([conv, mul], {"w": w.copy(), "b": b.copy(), "beta": beta.copy()})
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].op_type, "Conv")
        y_opt = _conv2d_ref(x, arrays["w"], arrays["b"], stride=1, pad=1)
        np.testing.assert_allclose(y_opt, y_ref, atol=1e-5, rtol=1e-5)

    def test_deconv_to_conv_d2s_equivalence(self):
        rng = np.random.default_rng(13)
        x = rng.standard_normal((1, 6, 7, 9)).astype(np.float32)
        w_ct = rng.standard_normal((6, 8, 4, 4)).astype(np.float32)
        b_ct = rng.standard_normal((8,)).astype(np.float32)

        # Standalone ConvTranspose(4,2,1) -> Conv(3,1,1) + D2S(2, CRD)
        y_ref = _conv_transpose2d_ref(x, w_ct, b_ct, stride=2, pad=1)
        w_new, b_new, bs = _ct4x4_s2_p1_to_conv3x3_d2s_weights(w_ct, b_ct, fuse_d2s2_crd=False)
        self.assertEqual(bs, 2)
        y_opt = _d2s_crd(_conv2d_ref(x, w_new, b_new, stride=1, pad=1), 2)
        np.testing.assert_allclose(y_opt, y_ref, atol=1e-5, rtol=1e-5)

        # Fused ConvTranspose(4,2,1) + D2S(2, CRD) -> Conv(3,1,1) + D2S(4, CRD)
        y_ref_fused = _d2s_crd(y_ref, 2)
        ct_node = helper.make_node("ConvTranspose", ["x", "w", "b"], ["ct"], name="lc", kernel_shape=[4, 4], strides=[2, 2], pads=[1, 1, 1, 1])
        d2s_node = helper.make_node("DepthToSpace", ["ct"], ["y"], name="d2s", blocksize=2, mode="CRD")
        nodes, arrays = rewrite_conv_transpose_to_conv_d2s([ct_node, d2s_node], {"w": w_ct, "b": b_ct})
        self.assertEqual([n.op_type for n in nodes], ["Conv", "DepthToSpace"])
        self.assertEqual(helper.get_attribute_value(nodes[1].attribute[0]), 4)
        y_opt_fused = _d2s_crd(_conv2d_ref(x, arrays[nodes[0].input[1]], arrays[nodes[0].input[2]], stride=1, pad=1), 4)
        np.testing.assert_allclose(y_opt_fused, y_ref_fused, atol=1e-5, rtol=1e-5)

    def test_real_pth_auto_detect_and_export(self):
        if not (WEIGHTS_DIR / "rife422_lite.pth").is_file():
            self.skipTest("Local real .pth test weights not present")

        sd422 = load_pth_state_dict(WEIGHTS_DIR / "rife422_lite.pth")
        sp422 = infer_spec_from_state_dict(sd422, name="4.22_lite")
        self.assertEqual((sp422.c_enc, sp422.c_feat, sp422.scales, sp422.modulo), (4, 8, (8, 4, 2, 1), 32))
        self.assertNotIn("torch", sys.modules)

        sd426 = load_pth_state_dict(WEIGHTS_DIR / "rife426.pth")
        sp426 = infer_spec_from_state_dict(sd426, name="4.26")
        self.assertEqual((sp426.c_enc, sp426.c_feat, sp426.scales, sp426.modulo), (4, 8, (16, 8, 4, 2, 1), 64))

        sd426h = load_pth_state_dict(WEIGHTS_DIR / "rife426_heavy.pth")
        sp426h = infer_spec_from_state_dict(sd426h, name="4.26_heavy")
        self.assertEqual((sp426h.c_enc, sp426h.c_feat, sp426h.scales, sp426h.modulo), (16, 8, (16, 8, 4, 2, 1), 64))

        with tempfile.TemporaryDirectory() as tmp:
            sp, paths = load_weights_to_split_onnx(WEIGHTS_DIR / "rife422_lite.pth", out_dir=tmp)
            self.assertEqual(set(paths.keys()), {"enc", "b0", "b1", "b2", "b3"})
            enc_m = onnx.load(str(paths["enc"]))
            self.assertEqual([n.op_type for n in enc_m.graph.node][-2:], ["Conv", "DepthToSpace"])
            b3_m = onnx.load(str(paths["b3"]))
            # 4.22_lite b3 has 28ch (<=32) so input stays NCHW [1, 28, H, W]; lastconv rewritten to Conv3x3 + D2S(4)
            self.assertEqual(b3_m.graph.input[0].type.tensor_type.shape.dim[1].dim_value, 28)
            op_types = [n.op_type for n in b3_m.graph.node]
            self.assertNotIn("Mul", op_types)
            self.assertNotIn("ConvTranspose", op_types)
            self.assertEqual(op_types[-2:], ["Conv", "DepthToSpace"])
            self.assertEqual(helper.get_attribute_value(b3_m.graph.node[-1].attribute[0]), 4)
            # Dead channels pruned to 5 final channels (5 * 16 = 80 conv outputs before D2S4)
            b3_lc = b3_m.graph.node[-2]
            inits = {x.name: numpy_helper.to_array(x) for x in b3_m.graph.initializer}
            self.assertEqual(inits[b3_lc.input[1]].shape[0], 80)

        with tempfile.TemporaryDirectory() as tmp_h:
            sp_h, paths_h = load_weights_to_split_onnx(WEIGHTS_DIR / "rife426_heavy.pth", out_dir=tmp_h)
            b4_h = onnx.load(str(paths_h["b4"]))
            # 4.26_heavy b4 has 52ch (>32) at scale=1 -> 8-aligned NHWC [1, H, W, 56] with leading Transpose
            self.assertEqual(b4_h.graph.input[0].type.tensor_type.shape.dim[3].dim_value, 56)
            self.assertEqual(b4_h.graph.node[0].op_type, "Transpose")
            self.assertEqual([n.op_type for n in b4_h.graph.node][-2:], ["Conv", "DepthToSpace"])
            # Coarse block b3 stays NCHW [1, 52, H, W]
            b3_h = onnx.load(str(paths_h["b3"]))
            self.assertEqual(b3_h.graph.input[0].type.tensor_type.shape.dim[1].dim_value, 52)

    def test_prelu_auto_detection(self):
        # Synthetic minimal RIFE 4.15-like state_dict with PRelu slopes
        sd = {
            "module.encode.cnn0.weight": np.zeros((16, 3, 3, 3), dtype=np.float32),
            "module.encode.cnn0.bias": np.zeros((16,), dtype=np.float32),
            "module.encode.cnn0.1.weight": np.full((16,), 0.1, dtype=np.float32),
            "module.encode.cnn3.bias": np.zeros((8,), dtype=np.float32),
            "module.block0.conv0.0.0.weight": np.zeros((64, 23, 3, 3), dtype=np.float32),
            "module.block0.lastconv.0.weight": np.zeros((64, 52, 4, 4), dtype=np.float32),
            "module.block1.conv0.0.0.weight": np.zeros((64, 36, 3, 3), dtype=np.float32),
            "module.block1.lastconv.0.weight": np.zeros((64, 52, 4, 4), dtype=np.float32),
            "module.block2.lastconv.0.weight": np.zeros((64, 52, 4, 4), dtype=np.float32),
        }
        sp = infer_spec_from_state_dict(sd, name="4.15")
        self.assertEqual(sp.activation, "prelu")
        self.assertEqual(sp.c_enc, 8)
        self.assertEqual(sp.c_feat, 8)
        self.assertEqual(sp.n_blocks, 3)
        self.assertEqual(sp.scales, (4, 2, 1))
        self.assertEqual(sp.modulo, 32)


class TestCudaFusedOffline(unittest.TestCase):
    def test_pack_w_tap_u32_exact_layout_and_padding(self):
        from neo_rife.backends.cuda_fused import _pack_w_tap_u32

        rng = np.random.default_rng(123)
        w = rng.uniform(-1.0, 1.0, size=(12, 24, 3, 3)).astype(np.float32)
        packed = _pack_w_tap_u32(w, n_pad=16, k_pad=32)
        self.assertEqual(packed.shape, (2, 9, 2, 64))
        self.assertEqual(packed.dtype, np.uint32)

        w16 = w.astype(np.float16)
        for kt in range(2):
            for ky in range(3):
                for kx in range(3):
                    tap = ky * 3 + kx
                    for nt in range(2):
                        for lane in range(32):
                            gid = lane >> 2
                            tg = lane & 3
                            n = nt * 8 + gid
                            for half_idx in (0, 1):
                                u = packed[kt, tap, nt, half_idx * 32 + lane]
                                pair = np.array([u], dtype=np.uint32).view(np.float16)
                                k0 = kt * 16 + half_idx * 8 + tg * 2
                                exp0 = w16[n, k0, ky, kx] if (n < 12 and k0 < 24) else np.float16(0.0)
                                exp1 = w16[n, k0 + 1, ky, kx] if (n < 12 and k0 + 1 < 24) else np.float16(0.0)
                                self.assertEqual(pair[0], exp0)
                                self.assertEqual(pair[1], exp1)

    def test_pack_enc_conv0_rgba_u32_exact_layout(self):
        from neo_rife.backends.cuda_fused import _pack_enc_conv0_rgba_u32

        rng = np.random.default_rng(456)
        w = rng.uniform(-1.0, 1.0, size=(12, 3, 3, 3)).astype(np.float32)
        packed = _pack_enc_conv0_rgba_u32(w, n_pad=16)
        self.assertEqual(packed.shape, (16, 24))
        self.assertEqual(packed.dtype, np.uint32)
        unpacked = packed.view(np.float16).reshape(16, 12, 4)
        w16 = w.astype(np.float16)
        for ky in range(3):
            for kx in range(3):
                np.testing.assert_array_equal(unpacked[:12, ky * 3 + kx, :3], w16[:, :, ky, kx])
                np.testing.assert_array_equal(unpacked[:12, ky * 3 + kx, 3], np.zeros((12,), dtype=np.float16))
        np.testing.assert_array_equal(unpacked[:, 9:, :], np.zeros((16, 3, 4), dtype=np.float16))
        np.testing.assert_array_equal(unpacked[12:, :, :], np.zeros((4, 12, 4), dtype=np.float16))

    def test_pack_warp_conv0_c16_k_permutation(self):
        from neo_rife.backends.cuda_fused import _pack_warp_conv0_c16_u32

        for c_feat in (0, 8):
            k_orig = 44 + c_feat
            # Encode K-channel index directly in values so permutation is unambiguously verified
            w = np.zeros((16, k_orig, 3, 3), dtype=np.float32)
            for k in range(k_orig):
                w[:, k, :, :] = float(k + 1)
            packed = _pack_warp_conv0_c16_u32(w, n_pad=16, c_feat=c_feat)
            self.assertEqual(packed.shape, (4, 9, 2, 64))
            # Reconstruct permuted K vector at (n=0, tap=0)
            rec = np.zeros((64,), dtype=np.float16)
            for kt in range(4):
                for half_idx in (0, 1):
                    for tg in range(4):
                        u = packed[kt, 0, 0, half_idx * 32 + tg]
                        pair = np.array([u], dtype=np.uint32).view(np.float16)
                        rec[kt * 16 + half_idx * 8 + tg * 2] = pair[0]
                        rec[kt * 16 + half_idx * 8 + tg * 2 + 1] = pair[1]
            # [0..29] -> orig 0..29; [30..31] -> orig 38..39 (t, mask); [32..39] -> orig 30..37 (f1b)
            np.testing.assert_array_equal(rec[0:30], np.arange(1, 31, dtype=np.float16))
            np.testing.assert_array_equal(rec[30:32], np.array([39, 40], dtype=np.float16))
            np.testing.assert_array_equal(rec[32:40], np.arange(31, 39, dtype=np.float16))
            if c_feat == 8:
                np.testing.assert_array_equal(rec[40:48], np.arange(41, 49, dtype=np.float16))
                np.testing.assert_array_equal(rec[48:52], np.arange(49, 53, dtype=np.float16))
                np.testing.assert_array_equal(rec[52:64], np.zeros((12,), dtype=np.float16))
            else:
                np.testing.assert_array_equal(rec[40:44], np.arange(41, 45, dtype=np.float16))
                np.testing.assert_array_equal(rec[44:64], np.zeros((20,), dtype=np.float16))

    def test_validate_compatibility_and_auto_fallback(self):
        from unittest import mock
        from neo_rife.backends.cuda_fused import (
            FusedUnsupportedError,
            _load_state_dict,
            _validate_fused_compatibility,
        )

        # .onnx rejected cleanly by _load_state_dict
        with self.assertRaises(FusedUnsupportedError):
            _load_state_dict(Path("model.onnx"))

        # Valid synthetic head checkpoint passes, mismatched spec fails cleanly
        sd = {
            "encode.cnn0.weight": np.zeros((16, 3, 3, 3), dtype=np.float32),
            "encode.cnn1.weight": np.zeros((16, 16, 3, 3), dtype=np.float32),
            "encode.cnn2.weight": np.zeros((16, 16, 3, 3), dtype=np.float32),
            "encode.cnn3.weight": np.zeros((16, 4, 4, 4), dtype=np.float32),
            "encode.cnn3.bias": np.zeros((4,), dtype=np.float32),
            "block0.conv0.0.0.weight": np.zeros((32, 15, 3, 3), dtype=np.float32),
            "block0.conv0.1.0.weight": np.zeros((64, 32, 3, 3), dtype=np.float32),
            "block0.lastconv.0.weight": np.zeros((64, 52, 4, 4), dtype=np.float32),
            "block1.conv0.0.0.weight": np.zeros((16, 28, 3, 3), dtype=np.float32),
            "block1.conv0.1.0.weight": np.zeros((32, 16, 3, 3), dtype=np.float32),
            "block1.lastconv.0.weight": np.zeros((32, 52, 4, 4), dtype=np.float32),
        }
        sp = infer_spec_from_state_dict(sd, name="synth")
        _validate_fused_compatibility(sd, sp)
        with self.assertRaises(FusedUnsupportedError):
            _validate_fused_compatibility(sd, spec_for("4.26_heavy"))

        # backend="auto" falls back cleanly to CudaTrtBackend on FusedUnsupportedError
        sentinel = object()
        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "dummy.onnx"
            dummy.write_bytes(b"onnx")
            with mock.patch("neo_rife.backends.cuda_fused.CudaFusedBackend", side_effect=FusedUnsupportedError("sm_75")), \
                 mock.patch("neo_rife.backends.cuda_trt.CudaTrtBackend", return_value=sentinel) as m_trt:
                out = create_backend(dummy, backend="auto")
                self.assertIs(out, sentinel)
                m_trt.assert_called_once()

            # Non-existent weights file must raise FileNotFoundError instead of silently falling back
            missing = Path(tmp) / "missing.pth"
            with mock.patch("neo_rife.backends.cuda_fused.CudaFusedBackend", side_effect=FileNotFoundError("no weights")):
                with self.assertRaises(FileNotFoundError):
                    create_backend(missing, backend="auto")

        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("cupy", sys.modules)
        self.assertNotIn("tensorrt", sys.modules)

    def test_acc_mode_and_splitk_selection(self):
        from unittest import mock
        from neo_rife.backends.cuda_fused import _resolve_acc_mode, _select_resconv_ksplit

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEO_RIFE_ACC_MODE", None)
            self.assertEqual(_resolve_acc_mode(None), "fp16")
            self.assertEqual(_resolve_acc_mode("auto"), "fp16")
            self.assertEqual(_resolve_acc_mode("fp16"), "fp16")
            self.assertEqual(_resolve_acc_mode("fp32"), "fp32")
            with self.assertRaises(ValueError):
                _resolve_acc_mode("int4")

        with mock.patch.dict(os.environ, {"NEO_RIFE_ACC_MODE": "fp32"}):
            self.assertEqual(_resolve_acc_mode(None), "fp32")
            self.assertEqual(_resolve_acc_mode("fp16"), "fp16")

        # RTX 5070 Ti (46 SMs) & L4 (58 SMs) at 1080p: b0 (17x30 C=192) -> ks=3, b1 (34x60 C=128) -> ks=2, b2 -> ks=1
        self.assertEqual(_select_resconv_ksplit(17, 30, 192, 46), 3)
        self.assertEqual(_select_resconv_ksplit(17, 30, 192, 58), 3)  # L4: never over-splits to ks=6 (chunks >= 2)
        self.assertEqual(_select_resconv_ksplit(34, 60, 128, 46), 2)
        self.assertEqual(_select_resconv_ksplit(68, 120, 96, 46), 1)
        # Disabled when fp32 or without CUDA Graph
        self.assertEqual(_select_resconv_ksplit(17, 30, 192, 46, acc_f16=False), 1)
        self.assertEqual(_select_resconv_ksplit(17, 30, 192, 46, use_cuda_graph=False), 1)
        # High-SM GPUs (A100 108 SMs, H100 132 SMs, G4 188 SMs): respects ks <= 4 and chunks_per_cta >= 2
        self.assertEqual(_select_resconv_ksplit(17, 30, 192, 188), 3)
        self.assertEqual(_select_resconv_ksplit(34, 60, 128, 188), 2)
        self.assertEqual(_select_resconv_ksplit(17, 30, 384, 188), 4)
        self.assertEqual(_select_resconv_ksplit(68, 120, 96, 200), 1)

    def test_v4_autotune_cache_and_analytical_tactics(self):
        from unittest import mock
        from neo_rife.backends._tactics import (
            TacticCache,
            fatbin_fingerprint,
            make_device_key,
            resolve_autotune_mode,
        )
        from neo_rife.backends.cuda_fused import (
            _analytical_conv_s2_tactic,
            _analytical_resconv_wide_tactic,
        )

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEO_RIFE_AUTOTUNE", None)
            self.assertEqual(resolve_autotune_mode(None), "auto")
            self.assertEqual(resolve_autotune_mode(True), "auto")
            self.assertEqual(resolve_autotune_mode(False), "off")
            self.assertEqual(resolve_autotune_mode("off"), "off")
            self.assertEqual(resolve_autotune_mode("force"), "force")
            with self.assertRaises(ValueError):
                resolve_autotune_mode("bogus")

        with mock.patch.dict(os.environ, {"NEO_RIFE_AUTOTUNE": "0"}):
            self.assertEqual(resolve_autotune_mode(None), "off")
            self.assertEqual(resolve_autotune_mode("auto"), "auto")

        # Analytical Roofline dispatch adapts cleanly across L4 (58 SMs) vs G4 (188 SMs)
        self.assertEqual(_analytical_resconv_wide_tactic(136, 240, 128, 58), "wide64_8x16")
        self.assertEqual(_analytical_resconv_wide_tactic(136, 240, 96, 58), "wide48_8x16")
        self.assertEqual(_analytical_resconv_wide_tactic(17, 30, 192, 58), "splitk_3")
        self.assertEqual(_analytical_resconv_wide_tactic(136, 240, 128, 58, acc_f16=False), "wide32")
        self.assertEqual(_analytical_conv_s2_tactic(34, 60, 96, 192, 58), "f16_32")
        self.assertEqual(_analytical_conv_s2_tactic(272, 480, 64, 128, 58), "f16_64")
        self.assertEqual(_analytical_conv_s2_tactic(272, 480, 32, 64, 58, acc_f16=False), "f32")

        # Persistent TacticCache roundtrip & automatic fatbin-upgrade invalidation
        dev = {"name": "NVIDIA L4", "sm": (8, 9), "sm_count": 58, "driver_version": 13000}
        k1 = make_device_key(dev, fatbin_fingerprint(b"fatbin_v4"), "fp16", True)
        k2 = make_device_key(dev, fatbin_fingerprint(b"fatbin_v5"), "fp16", True)
        self.assertNotEqual(k1, k2)
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "tactics_v4.json"
            c1 = TacticCache(cp, k1)
            self.assertIsNone(c1.get("rcw:136x240x128"))
            c1.set("rcw:136x240x128", "wide64_8x16")
            self.assertTrue(c1.save())
            c1_reload = TacticCache(cp, k1)
            self.assertEqual(c1_reload.get("rcw:136x240x128"), "wide64_8x16")
            c2 = TacticCache(cp, k2)
            self.assertIsNone(c2.get("rcw:136x240x128"))
            c1_force = TacticCache(cp, k1, ignore_existing=True)
            self.assertIsNone(c1_force.get("rcw:136x240x128"))

    def test_v5_high_sm_candidates_and_hysteresis_ranking(self):
        from neo_rife.backends._tactics import TACTIC_SCHEMA_VERSION, benchmark_candidates
        from neo_rife.backends.cuda_fused import (
            _analytical_resconv_small_tactic,
            _candidate_resconv_ksplits,
        )

        self.assertEqual(TACTIC_SCHEMA_VERSION, 5)
        # High-SM Split-K exploration expands on A100 (108 SMs) and G4 (188 SMs)
        self.assertEqual(_candidate_resconv_ksplits(17, 30, 192, 108), [2, 3, 6])
        self.assertEqual(_candidate_resconv_ksplits(34, 60, 128, 108), [2, 4])
        self.assertEqual(_candidate_resconv_ksplits(17, 30, 384, 188), [2, 3, 4, 6, 12])
        self.assertEqual(_candidate_resconv_ksplits(68, 120, 96, 108), [3])
        # Full-SMEM ResConv 48/64 analytical tile choice adapts to SM count
        self.assertEqual(_analytical_resconv_small_tactic(136, 240, 64, 46), "f16_8x16")
        self.assertEqual(_analytical_resconv_small_tactic(136, 240, 64, 58), "f16_8x16")
        self.assertEqual(_analytical_resconv_small_tactic(136, 240, 64, 108), "f16_4x16")
        self.assertEqual(_analytical_resconv_small_tactic(136, 240, 64, 188), "f16_4x16")
        self.assertEqual(_analytical_resconv_small_tactic(136, 240, 64, 108, acc_f16=False), "f32")

        # Per-round relative-ratio ranking + 2% hysteresis resists clock drift & micro-noise
        class _FakeRt:
            def __init__(self, sched: dict[str, list[float]]):
                self._sched = {k: list(v) for k, v in sched.items()}
                self._last = None
                self._ev = 0

            def cudaEventCreate(self):
                self._ev += 1
                return 0, self._ev

            def cudaEventDestroy(self, _ev):
                return 0

            def cudaEventRecord(self, _ev, _s):
                return 0

            def cudaEventSynchronize(self, _ev):
                return 0

            def cudaStreamSynchronize(self, _s):
                return 0

            def cudaEventElapsedTime(self, _a, _b):
                return 0, self._sched[self._last].pop(0)

        # Case 1: Candidate B is only 1% faster under a 20% upward clock drift -> default A stays winner!
        drift = [1.00, 1.04, 1.08, 1.12, 1.16, 1.20]
        rt1 = _FakeRt({
            "A": [0.5] + [1.0 * d for d in drift],   # pilot + 6 rounds
            "B": [0.99 * d for d in drift],          # 1% faster (< 2% hysteresis)
        })
        w1, _ = benchmark_candidates(
            rt1, 1,
            [("A", lambda _s: setattr(rt1, "_last", "A")), ("B", lambda _s: setattr(rt1, "_last", "B"))],
            capture_stream=0, warmup=0, samples=6, default_hysteresis=0.02,
        )
        self.assertEqual(w1, "A")

        # Case 2: Candidate B is genuinely 5% faster -> B wins cleanly despite clock drift!
        rt2 = _FakeRt({
            "A": [0.5] + [1.0 * d for d in drift],
            "B": [0.95 * d for d in drift],
        })
        w2, _ = benchmark_candidates(
            rt2, 1,
            [("A", lambda _s: setattr(rt2, "_last", "A")), ("B", lambda _s: setattr(rt2, "_last", "B"))],
            capture_stream=0, warmup=0, samples=6, default_hysteresis=0.02,
        )
        self.assertEqual(w2, "B")

    def test_sm75_tensor_core_guard(self):
        from unittest import mock
        from neo_rife.backends.cuda_fused import _sm75_has_tensor_cores

        tc_names = (
            "Tesla T4",
            "NVIDIA T4",
            "NVIDIA T4G",
            "Tesla T10",
            "GRID T4-8Q",
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 2060 SUPER",
            "NVIDIA GeForce RTX 2070",
            "NVIDIA GeForce RTX 2080 Ti",
            "TITAN RTX",
            "Quadro RTX 3000 with Max-Q Design",
            "Quadro RTX 6000",
            "Quadro RTX 8000",
            "GRID RTX6000-4Q",
            "NVIDIA RTX T10-8",
        )
        non_tc_names = (
            "NVIDIA GeForce GTX 1630",
            "NVIDIA GeForce GTX 1650",
            "NVIDIA GeForce GTX 1650 Ti",
            "NVIDIA GeForce GTX 1650 SUPER",
            "NVIDIA GeForce GTX 1660",
            "NVIDIA GeForce GTX 1660 SUPER",
            "NVIDIA GeForce GTX 1660 Ti",
            "NVIDIA GeForce MX450",
            "NVIDIA GeForce MX550",
            "NVIDIA T400",
            "NVIDIA T500",
            "NVIDIA T550",
            "NVIDIA T600 Laptop GPU",
            "NVIDIA T1000",
            "Quadro T1000",
            "Quadro T1200",
            "Quadro T2000 with Max-Q Design",
            "NVIDIA CMP 30HX",
            "",
            "Unknown Turing Device",
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEO_RIFE_FORCE_SM75_TC", None)
            for name in tc_names:
                self.assertTrue(_sm75_has_tensor_cores(name), f"Expected TC allow for {name!r}")
            for name in non_tc_names:
                self.assertFalse(_sm75_has_tensor_cores(name), f"Expected non-TC reject for {name!r}")

        with mock.patch.dict(os.environ, {"NEO_RIFE_FORCE_SM75_TC": "1"}):
            self.assertTrue(_sm75_has_tensor_cores("Unknown OEM TU104"))
            self.assertTrue(_sm75_has_tensor_cores("NVIDIA GeForce GTX 1660 Ti"))

        with mock.patch.dict(os.environ, {"NEO_RIFE_FORCE_SM75_TC": "0"}):
            self.assertFalse(_sm75_has_tensor_cores("Tesla T4"))
            self.assertFalse(_sm75_has_tensor_cores("NVIDIA GeForce RTX 2080 Ti"))


class TestRootComfyImport(unittest.TestCase):
    def test_root_init_exports_node_mappings(self):
        spec = importlib.util.spec_from_file_location("neon_rife_root_entry", REPO_ROOT / "__init__.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertIn("NeonRifeVFI", mod.NODE_CLASS_MAPPINGS)
        self.assertIn("NeonRifeVFI", mod.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("NeoRifeVFI", mod.NODE_CLASS_MAPPINGS)
        self.assertIn("NeoRifeVFI", mod.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("cupy", sys.modules)

    def test_neon_rife_package_alias_env_and_comfy_cache_key(self):
        from unittest import mock
        import neo_rife
        import neo_rife.backends.cuda_fused as legacy_cf
        import neon_rife
        import neon_rife.backends.cuda_fused as canon_cf
        from neon_rife.backends._tactics import resolve_autotune_mode, resolve_tactics_cache_path
        from neon_rife.comfy_nodes import _resolve_cache_key

        # Canonical package & legacy shim share identical classes, version, and module objects
        import re as _re
        pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m_ver = _re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, _re.M)
        self.assertIsNotNone(m_ver)
        self.assertEqual(neon_rife.__version__, m_ver.group(1))
        self.assertEqual(neo_rife.__version__, neon_rife.__version__)
        self.assertIs(neon_rife.NeonRife, neo_rife.NeoRife)
        self.assertIs(neon_rife.NeonRife, neo_rife.NeonRife)
        self.assertIs(legacy_cf, canon_cf)
        self.assertIs(legacy_cf.CudaFusedBackend, canon_cf.CudaFusedBackend)

        # Dual NEON_RIFE_* (priority) + legacy NEO_RIFE_* fallback across all env vars
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in (
                "NEON_RIFE_ACC_MODE", "NEO_RIFE_ACC_MODE",
                "NEON_RIFE_AUTOTUNE", "NEO_RIFE_AUTOTUNE",
                "NEON_RIFE_FORCE_SM75_TC", "NEO_RIFE_FORCE_SM75_TC",
                "NEON_RIFE_CACHE_DIR", "NEO_RIFE_CACHE_DIR",
                "NEON_RIFE_COARSE_MIP", "NEO_RIFE_COARSE_MIP",
            ):
                os.environ.pop(k, None)

            with mock.patch.dict(os.environ, {"NEO_RIFE_ACC_MODE": "fp32", "NEON_RIFE_ACC_MODE": "fp16"}):
                self.assertEqual(canon_cf._resolve_acc_mode(None), "fp16")
            with mock.patch.dict(os.environ, {"NEON_RIFE_ACC_MODE": "fp32"}):
                self.assertEqual(canon_cf._resolve_acc_mode(None), "fp32")
            with mock.patch.dict(os.environ, {"NEON_RIFE_AUTOTUNE": "off", "NEO_RIFE_AUTOTUNE": "force"}):
                self.assertEqual(resolve_autotune_mode(None), "off")
            with mock.patch.dict(os.environ, {"NEON_RIFE_FORCE_SM75_TC": "0", "NEO_RIFE_FORCE_SM75_TC": "1"}):
                self.assertFalse(canon_cf._sm75_has_tensor_cores("Tesla T4"))
            with mock.patch.dict(os.environ, {"NEON_RIFE_CACHE_DIR": "/tmp/neon_cache_test"}):
                self.assertIn("neon_cache_test", str(resolve_tactics_cache_path(None)))

            # ComfyUI cache key distinguishes acc_mode, autotune, and COARSE_MIP
            k_a = _resolve_cache_key("w.pth", "auto", True, acc_mode="fp16", autotune="auto")
            k_b = _resolve_cache_key("w.pth", "auto", True, acc_mode="fp32", autotune="auto")
            k_c = _resolve_cache_key("w.pth", "auto", True, acc_mode="fp16", autotune="off")
            self.assertNotEqual(k_a, k_b)
            self.assertNotEqual(k_a, k_c)
            with mock.patch.dict(os.environ, {"NEON_RIFE_COARSE_MIP": "0"}):
                k_d = _resolve_cache_key("w.pth", "auto", True, acc_mode="fp16", autotune="auto")
            self.assertNotEqual(k_a, k_d)

        # Low-TDP Turing T4 guard preserves 110W RTX 2060M 4x16 while guarding 70W T4,
        # and sm_75 narrow c_enc<=4 falls back to faster FP32 enc_d2s2
        self.assertTrue(canon_cf._is_low_tdp_sm75((7, 5), "Tesla T4"))
        self.assertTrue(canon_cf._is_low_tdp_sm75((7, 5), "NVIDIA T4G"))
        self.assertFalse(canon_cf._is_low_tdp_sm75((7, 5), "NVIDIA GeForce RTX 2060"))
        self.assertFalse(canon_cf._is_low_tdp_sm75((8, 9), "NVIDIA L4"))
        self.assertFalse(canon_cf._use_enc_d2s2_f16(True, (7, 5), 4))
        self.assertTrue(canon_cf._use_enc_d2s2_f16(True, (7, 5), 8))
        self.assertTrue(canon_cf._use_enc_d2s2_f16(True, (7, 5), 16))
        self.assertTrue(canon_cf._use_enc_d2s2_f16(True, (8, 9), 4))
        self.assertFalse(canon_cf._use_enc_d2s2_f16(False, (8, 9), 16))

    def test_comfy_requirements_and_weight_discovery_ignores_checkpoints(self):
        import types
        from unittest import mock
        from neon_rife import comfy_nodes

        req = REPO_ROOT / "requirements.txt"
        self.assertTrue(req.is_file())
        req_text = req.read_text(encoding="utf-8")
        self.assertIn("numpy", req_text)
        self.assertIn("cuda-python", req_text)

        with tempfile.TemporaryDirectory() as td:
            models = Path(td) / "models"
            (models / "checkpoints").mkdir(parents=True)
            (models / "frame_interpolation").mkdir(parents=True)
            (models / "checkpoints" / "sdxl_base.safetensors").write_bytes(b"0")
            (models / "frame_interpolation" / "rife426.pth").write_bytes(b"0")
            (models / "frame_interpolation" / "ignored.onnx").write_bytes(b"0")

            fake_fp = types.ModuleType("folder_paths")
            fake_fp.models_dir = str(models)
            fake_fp.get_folder_paths = lambda key: [str(models / key)] if (models / key).is_dir() else []

            with mock.patch.dict(sys.modules, {"folder_paths": fake_fp}):
                found = comfy_nodes._discover_weight_files()
                # Bare filename, relative 'weights/...' path, quoted path, and 'auto' all resolve cleanly
                res_bare = comfy_nodes._resolve_weight_path("rife426.pth")
                res_rel = comfy_nodes._resolve_weight_path("weights/rife426.pth")
                res_quoted = comfy_nodes._resolve_weight_path('"rife426.pth"')
                res_auto = comfy_nodes._resolve_weight_path("auto")
            names = [Path(p).name for p in found]
            self.assertIn("rife426.pth", names)
            self.assertNotIn("sdxl_base.safetensors", names)
            self.assertNotIn("ignored.onnx", names)
            for resolved in (res_bare, res_rel, res_quoted, res_auto):
                self.assertEqual(Path(resolved).name, "rife426.pth")
                self.assertTrue(Path(resolved).is_file())

    def test_hub_aliases_offline_and_comfy_safetensors_blocks_prefix(self):
        from unittest import mock
        from neon_rife import cli, hub

        # Alias normalization (never treats file paths or extensions as aliases)
        self.assertEqual(hub.canonical_model_name("4.26"), "4.26")
        self.assertEqual(hub.canonical_model_name("rife426"), "4.26")
        self.assertEqual(hub.canonical_model_name("rife_v4.26_heavy"), "4.26_heavy")
        self.assertEqual(hub.canonical_model_name("default"), "4.26")
        self.assertEqual(hub.canonical_model_name("425heavy"), "4.25_heavy")
        self.assertIsNone(hub.canonical_model_name("weights/rife426.pth"))
        self.assertIsNone(hub.canonical_model_name("rife426.pth"))
        self.assertIsNone(hub.canonical_model_name("4.15_lite"))

        # HF_ENDPOINT override
        self.assertTrue(
            hub.MODEL_REGISTRY["4.26"]
            .url("https://hf-mirror.com/")
            .startswith("https://hf-mirror.com/Comfy-Org/frame_interpolation/resolve/main/")
        )

        # Cached hit + offline miss + nonexistent path error
        with tempfile.TemporaryDirectory() as td:
            asset = hub.MODEL_REGISTRY["4.26"]
            wdir = Path(td) / "weights"
            wdir.mkdir(parents=True)
            cached_file = wdir / asset.filename
            # Write exact expected size via sparse/zero file for cache-hit path check
            with cached_file.open("wb") as f:
                f.truncate(asset.size_bytes)
            resolved = hub.resolve_weights_path("4.26", cache_dir=td, auto_download=False)
            self.assertEqual(resolved, cached_file.resolve())

            with mock.patch.dict(os.environ, {"NEON_RIFE_OFFLINE": "1"}):
                with self.assertRaises(FileNotFoundError):
                    hub.resolve_weights_path("4.26_heavy", cache_dir=td, auto_download=True)

            with self.assertRaises(FileNotFoundError):
                hub.resolve_weights_path(Path(td) / "missing.pth", cache_dir=td)

            # Comfy-Org safetensors 'blocks.0.*' -> 'block0.*' normalization
            st_path = Path(td) / "comfy_rife.safetensors"
            _write_safetensors(
                st_path,
                {
                    "blocks.0.conv0.0.0.weight": ("F32", np.ones((4, 3, 3, 3), dtype=np.float32)),
                    "blocks.4.lastconv.0.bias": ("F32", np.zeros((16,), dtype=np.float32)),
                },
            )
            sd = load_safetensors_state_dict(st_path)
            self.assertIn("block0.conv0.0.0.weight", sd)
            self.assertIn("block4.lastconv.0.bias", sd)
            self.assertNotIn("blocks.0.conv0.0.0.weight", sd)

        # CLI VideoToolbox encoder commands & --list-models
        from fractions import Fraction
        vt_h264 = cli._build_encoder_cmd(
            "ffmpeg", 1920, 1080, Fraction(60, 1), Path("out.mp4"), Path("in.mp4"),
            has_audio=False, codec="h264_videotoolbox", crf=18,
        )
        self.assertIn("h264_videotoolbox", vt_h264)
        self.assertIn("-q:v", vt_h264)

        vt_hevc = cli._build_encoder_cmd(
            "ffmpeg", 1920, 1080, Fraction(60, 1), Path("out.mp4"), Path("in.mp4"),
            has_audio=True, codec="hevc_videotoolbox", crf=18,
        )
        self.assertIn("hevc_videotoolbox", vt_hevc)
        self.assertIn("hvc1", vt_hevc)
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["--list-models"]), 0)
        self.assertIn("4.26*", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
