"""Offline unit tests for NeoRIFE (zero GPU required)."""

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

from neo_rife.backends import create_backend
from neo_rife.spec import (
    MODEL_SPECS,
    compute_pad_dims,
    compute_work_dims,
    infer_spec_from_state_dict,
    spec_for,
)
from neo_rife.weights import (
    _ct4x4_s2_p1_to_conv3x3_d2s_weights,
    fold_mul_into_conv,
    load_pth_state_dict,
    load_safetensors_state_dict,
    load_weights_to_split_onnx,
    rewrite_conv_transpose_to_conv_d2s,
)

def _resolve_weights_dir() -> Path:
    env = os.environ.get("NEO_RIFE_TEST_WEIGHTS_DIR")
    if env:
        return Path(env)
    local = REPO_ROOT / "weights"
    if local.is_dir():
        return local
    return Path.home() / ".cache" / "neo_rife" / "test_weights"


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
            # No Mul nodes left (beta folded!)
            self.assertNotIn("Mul", [n.op_type for n in b3_m.graph.node])
            # Dead channels pruned to 20
            b3_lc = [n for n in b3_m.graph.node if n.op_type == "ConvTranspose"][0]
            inits = {x.name: numpy_helper.to_array(x) for x in b3_m.graph.initializer}
            self.assertEqual(inits[b3_lc.input[1]].shape[1], 20)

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


class TestRootComfyImport(unittest.TestCase):
    def test_root_init_exports_node_mappings(self):
        spec = importlib.util.spec_from_file_location("neo_rife_root_entry", REPO_ROOT / "__init__.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertIn("NeoRifeVFI", mod.NODE_CLASS_MAPPINGS)
        self.assertIn("NeoRifeVFI", mod.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("cupy", sys.modules)


if __name__ == "__main__":
    unittest.main()
