"""Zero-PyTorch weight readers (.pth/.pkl/.safetensors/.onnx) and ONNX subgraph synthesis.

Features:
* Strictly restricted zip pickle unpickler for PyTorch ``.pth`` / ``.pkl`` checkpoints
  (zero ``torch`` import, rejects arbitrary globals with :class:`pickle.UnpicklingError`).
* Zero-dependency ``.safetensors`` reader supporting ``F32``, ``F16``, and ``BF16``.
* Direct pure-conv split ONNX synthesis from ``state_dict`` (with automatic
  :class:`RifeSpec` inference, ``LeakyRelu`` / ``PRelu`` support, ``beta`` folding,
  dead-channel pruning, and ``ConvTranspose(4x4, s=2) -> Conv(3x3, s=1) + DepthToSpace``
  algebraic rewriting).
* Existing full ``.onnx`` splitter with the same algebraic optimizations.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import hashlib
import io
import json
from pathlib import Path
import pickle
import struct
import zipfile

import numpy as np

from .spec import RifeSpec, infer_spec_from_state_dict, spec_for

__all__ = [
    "SUBGRAPH_SCHEMA",
    "load_pth_state_dict",
    "load_safetensors_state_dict",
    "fold_mul_into_conv",
    "rewrite_conv_transpose_to_conv_d2s",
    "export_state_dict_to_split_onnx",
    "split_rife_onnx",
    "load_weights_to_split_onnx",
    "file_sha256",
]

SUBGRAPH_SCHEMA = 3


def _bf16_bytes_to_f32(raw: bytes, numel: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2", count=numel)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).copy()


def _strip_module_prefix(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        # Normalize Comfy-Org/frame_interpolation safetensors naming (blocks.0.* -> block0.*)
        if nk.startswith("blocks."):
            parts = nk.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                nk = f"block{parts[1]}.{parts[2]}"
        out[nk] = v
    # Normalize RIFE 4.13_lite nn.Sequential encoder keys (encode.{0,2,4,6}) to encode.cnn{0,1,2,3}
    if "encode.cnn3.bias" not in out and "encode.6.bias" in out:
        for seq_i, cnn_i in ((0, 0), (2, 1), (4, 2), (6, 3)):
            for suf in ("weight", "bias"):
                src = f"encode.{seq_i}.{suf}"
                if src in out:
                    out[f"encode.cnn{cnn_i}.{suf}"] = out[src]
    return out


class _RestrictedStorage:
    __slots__ = ("dtype_tag", "itemsize", "key")

    def __init__(self, dtype_tag: str, itemsize: int, key: str):
        self.dtype_tag = dtype_tag
        self.itemsize = itemsize
        self.key = key


def _reconstruct_tensor_from_bytes(
    raw: bytes,
    dtype_tag: str,
    offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
) -> np.ndarray:
    itemsize = 4 if dtype_tag == "f32" else 2
    if dtype_tag == "f32":
        flat = np.frombuffer(raw, dtype="<f4")
    elif dtype_tag == "f16":
        flat = np.frombuffer(raw, dtype="<f2")
    elif dtype_tag == "bf16":
        flat = np.frombuffer(raw, dtype="<u2")
    else:
        raise pickle.UnpicklingError(f"Unsupported storage dtype tag: {dtype_tag}")

    if not size:
        arr = flat[offset : offset + 1].reshape(())
    else:
        max_idx = offset + sum((d - 1) * st for d, st in zip(size, stride) if d > 0)
        if any(d == 0 for d in size):
            arr = np.empty(size, dtype=flat.dtype)
        elif max_idx >= flat.size:
            raise pickle.UnpicklingError(
                f"Tensor bounds ({max_idx}) exceed storage length ({flat.size}) for itemsize={itemsize}"
            )
        else:
            byte_strides = tuple(st * itemsize for st in stride)
            view = np.lib.stride_tricks.as_strided(
                flat[offset:],
                shape=size,
                strides=byte_strides,
            )
            arr = np.ascontiguousarray(view)

    if dtype_tag == "bf16":
        u32 = arr.astype(np.uint32) << np.uint32(16)
        return np.ascontiguousarray(u32.view(np.float32))
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_pth_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """Load a PyTorch zip checkpoint (``.pth`` / ``.pkl``) without importing PyTorch.

    Security: uses a strictly allow-listed :class:`pickle.Unpickler` that only
    permits ``collections.OrderedDict``, ``builtins.{dict,tuple,list}``,
    ``torch._utils._rebuild_tensor_v2``, and ``torch.{Float,Half,BFloat16}Storage``.
    Any other class raises :class:`pickle.UnpicklingError`.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with zipfile.ZipFile(ckpt_path, "r") as zf:
        names = zf.namelist()
        pkl_candidates = [n for n in names if n.endswith("data.pkl")]
        if not pkl_candidates:
            raise ValueError(
                f"Not a PyTorch zip checkpoint (missing data.pkl): {ckpt_path}"
            )
        pkl_name = pkl_candidates[0]
        prefix = pkl_name[: -len("data.pkl")]
        storage_cache: dict[str, bytes] = {}

        def _read_storage(key: str) -> bytes:
            if key not in storage_cache:
                member = f"{prefix}data/{key}"
                if member not in names:
                    raise KeyError(f"Missing tensor storage '{member}' in {ckpt_path}")
                storage_cache[key] = zf.read(member)
            return storage_cache[key]

        def _rebuild_tensor_v2(
            storage,
            storage_offset,
            size,
            stride,
            requires_grad=False,
            backward_hooks=None,
        ):
            if not isinstance(storage, _RestrictedStorage):
                raise pickle.UnpicklingError(f"Unexpected storage object: {type(storage)}")
            raw = _read_storage(storage.key)
            return _reconstruct_tensor_from_bytes(
                raw,
                storage.dtype_tag,
                int(storage_offset),
                tuple(int(d) for d in size),
                tuple(int(s) for s in stride),
            )

        _ALLOWED_STORAGE = {
            "FloatStorage": ("f32", 4),
            "HalfStorage": ("f16", 2),
            "BFloat16Storage": ("bf16", 2),
        }

        class _SafeRifeUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if (module, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                if module == "builtins" and name in ("dict", "tuple", "list"):
                    return {"dict": dict, "tuple": tuple, "list": list}[name]
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return _rebuild_tensor_v2
                if module == "torch" and name in _ALLOWED_STORAGE:
                    return _ALLOWED_STORAGE[name]
                raise pickle.UnpicklingError(
                    f"Disallowed pickle global in checkpoint: {module}.{name}"
                )

            def persistent_load(self, pid):
                if (
                    not isinstance(pid, tuple)
                    or len(pid) < 4
                    or pid[0] != "storage"
                ):
                    raise pickle.UnpicklingError(f"Unsupported persistent_load pid: {pid!r}")
                storage_type = pid[1]
                key = str(pid[2])
                if not isinstance(storage_type, tuple) or len(storage_type) != 2:
                    raise pickle.UnpicklingError(f"Disallowed storage type: {storage_type!r}")
                dtype_tag, itemsize = storage_type
                return _RestrictedStorage(dtype_tag, int(itemsize), key)

        raw_obj = _SafeRifeUnpickler(io.BytesIO(zf.read(pkl_name))).load()

    if not isinstance(raw_obj, dict):
        raise ValueError(f"Expected dict/OrderedDict state_dict, got {type(raw_obj)}")

    sd: dict[str, np.ndarray] = {}
    for k, v in raw_obj.items():
        if isinstance(v, np.ndarray):
            sd[str(k)] = np.ascontiguousarray(v, dtype=np.float32)
    return _strip_module_prefix(sd)


def load_safetensors_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """Load a ``.safetensors`` file into contiguous ``float32`` numpy arrays (zero deps)."""
    st_path = Path(path)
    if not st_path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {st_path}")

    with st_path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header: {st_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
        if hdr_len == 0 or hdr_len > (100 << 20):
            raise ValueError(f"Invalid safetensors header length {hdr_len}: {st_path}")
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        f.seek(0, io.SEEK_END)
        file_size = f.tell()

        sd: dict[str, np.ndarray] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = str(meta["dtype"]).upper()
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if start < 0 or end < start or data_start + end > file_size:
                raise ValueError(f"Out-of-bounds safetensors offset for '{name}'")
            f.seek(data_start + start)
            raw = f.read(end - start)
            numel = int(np.prod(shape)) if shape else 1
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4", count=numel).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2", count=numel).astype(np.float32).reshape(shape).copy()
            elif dtype == "BF16":
                arr = _bf16_bytes_to_f32(raw, numel).reshape(shape)
            else:
                raise ValueError(f"Unsupported safetensors dtype '{dtype}' for tensor '{name}'")
            sd[name] = np.ascontiguousarray(arr, dtype=np.float32)

    return _strip_module_prefix(sd)


def fold_mul_into_conv(
    nodes: list,
    init_arrays: dict[str, np.ndarray],
) -> tuple[list, dict[str, np.ndarray]]:
    """Algebraically fold ``Conv -> Mul(1, C, 1, 1)`` scale factors into Conv weights/bias."""
    from onnx import helper

    consumers: Counter[str] = Counter()
    for node in nodes:
        for inp in node.input:
            consumers[inp] += 1

    arrays = dict(init_arrays)
    out_nodes = []
    skip: set[int] = set()
    for i, node in enumerate(nodes):
        if i in skip:
            continue
        if (
            node.op_type == "Conv"
            and i + 1 < len(nodes)
            and nodes[i + 1].op_type == "Mul"
            and consumers[node.output[0]] == 1
        ):
            nxt = nodes[i + 1]
            conv_out = node.output[0]
            if conv_out in nxt.input:
                other = nxt.input[1] if nxt.input[0] == conv_out else nxt.input[0]
                w_name = node.input[1]
                if other in arrays and w_name in arrays:
                    c_out = int(arrays[w_name].shape[0])
                    s_arr = arrays[other]
                    if s_arr.size == c_out and s_arr.shape == (1, c_out, 1, 1):
                        scale = s_arr.reshape(c_out).astype(np.float32)
                        arrays[w_name] = (
                            arrays[w_name].astype(np.float32) * scale[:, None, None, None]
                        )
                        new_inputs = list(node.input)
                        if len(new_inputs) >= 3 and new_inputs[2] in arrays:
                            b_name = new_inputs[2]
                            arrays[b_name] = arrays[b_name].astype(np.float32) * scale
                        elif len(new_inputs) != 2:
                            out_nodes.append(node)
                            continue
                        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                        out_nodes.append(
                            helper.make_node(
                                "Conv",
                                inputs=new_inputs,
                                outputs=list(nxt.output),
                                name=node.name,
                                **attrs,
                            )
                        )
                        skip.add(i + 1)
                        continue
        out_nodes.append(node)
    return out_nodes, arrays


def _ct4x4_s2_p1_to_conv3x3_d2s_weights(
    w_ct: np.ndarray,
    b_ct: np.ndarray,
    *,
    fuse_d2s2_crd: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact algebraic rewrite of ``ConvTranspose(k=4, s=2, p=1)`` into ``Conv(k=3, s=1, p=1)``.

    Output tensor is followed by ``DepthToSpace(blocksize=2, mode='CRD')`` (or
    ``blocksize=4`` when fusing an adjacent ``DepthToSpace(2, CRD)``).
    """
    w_ct = np.asarray(w_ct, dtype=np.float32)  # (C_in, C_out, 4, 4)
    b_ct = np.asarray(b_ct, dtype=np.float32)  # (C_out,)
    c_in, c_out, _, _ = w_ct.shape

    if not fuse_d2s2_crd:
        w_new = np.zeros((c_out * 4, c_in, 3, 3), dtype=np.float32)
        b_new = np.zeros((c_out * 4,), dtype=np.float32)
        for oc in range(c_out):
            for r in range(2):
                for c in range(2):
                    out_k = oc * 4 + r * 2 + c
                    b_new[out_k] = b_ct[oc]
                    for di in (-1, 0, 1):
                        kh = r + 1 - 2 * di
                        if not (0 <= kh <= 3):
                            continue
                        for dj in (-1, 0, 1):
                            kw = c + 1 - 2 * dj
                            if not (0 <= kw <= 3):
                                continue
                            w_new[out_k, :, di + 1, dj + 1] = w_ct[:, oc, kh, kw]
        return w_new, b_new, 2

    if c_out % 4 != 0:
        raise ValueError(f"Cannot fuse DepthToSpace(2, CRD) with c_out={c_out}")
    c_final = c_out // 4
    w_new = np.zeros((c_final * 16, c_in, 3, 3), dtype=np.float32)
    b_new = np.zeros((c_final * 16,), dtype=np.float32)
    for ocf in range(c_final):
        for sub_r in range(2):
            for sub_c in range(2):
                oc = ocf * 4 + sub_r * 2 + sub_c
                for r in range(2):
                    for c in range(2):
                        big_r = 2 * r + sub_r
                        big_c = 2 * c + sub_c
                        out_k = ocf * 16 + big_r * 4 + big_c
                        b_new[out_k] = b_ct[oc]
                        for di in (-1, 0, 1):
                            kh = r + 1 - 2 * di
                            if not (0 <= kh <= 3):
                                continue
                            for dj in (-1, 0, 1):
                                kw = c + 1 - 2 * dj
                                if not (0 <= kw <= 3):
                                    continue
                                w_new[out_k, :, di + 1, dj + 1] = w_ct[:, oc, kh, kw]
    return w_new, b_new, 4


def rewrite_conv_transpose_to_conv_d2s(
    nodes: list,
    init_arrays: dict[str, np.ndarray],
) -> tuple[list, dict[str, np.ndarray]]:
    """Rewrite ``ConvTranspose(k=4, s=2, p=1, g=1)`` to ``Conv(k=3, s=1, p=1) + DepthToSpace``."""
    from onnx import helper

    consumers: Counter[str] = Counter()
    for node in nodes:
        for inp in node.input:
            consumers[inp] += 1

    arrays = dict(init_arrays)
    out_nodes = []
    skip: set[int] = set()
    for i, node in enumerate(nodes):
        if i in skip:
            continue
        if node.op_type == "ConvTranspose" and len(node.input) >= 2 and node.input[1] in arrays:
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            ks = list(attrs.get("kernel_shape", []))
            st = list(attrs.get("strides", []))
            pd = list(attrs.get("pads", []))
            dl = list(attrs.get("dilations", [1, 1]))
            grp = int(attrs.get("group", 1))
            out_pad = list(attrs.get("output_padding", [0, 0]))
            if (
                ks == [4, 4]
                and st == [2, 2]
                and pd == [1, 1, 1, 1]
                and dl == [1, 1]
                and grp == 1
                and all(p == 0 for p in out_pad)
            ):
                w_ct = arrays[node.input[1]]
                c_out = int(w_ct.shape[1])
                b_ct = (
                    arrays[node.input[2]]
                    if len(node.input) >= 3 and node.input[2] in arrays
                    else np.zeros((c_out,), dtype=np.float32)
                )
                fuse_d2s = False
                if (
                    i + 1 < len(nodes)
                    and nodes[i + 1].op_type == "DepthToSpace"
                    and consumers[node.output[0]] == 1
                    and nodes[i + 1].input[0] == node.output[0]
                ):
                    na = {a.name: helper.get_attribute_value(a) for a in nodes[i + 1].attribute}
                    mode = na.get("mode", b"DCR")
                    if isinstance(mode, bytes):
                        mode = mode.decode()
                    if int(na.get("blocksize", 0)) == 2 and mode == "CRD" and c_out % 4 == 0:
                        fuse_d2s = True

                w_new, b_new, out_bs = _ct4x4_s2_p1_to_conv3x3_d2s_weights(
                    w_ct, b_ct, fuse_d2s2_crd=fuse_d2s
                )
                final_out_name = nodes[i + 1].output[0] if fuse_d2s else node.output[0]
                if fuse_d2s:
                    skip.add(i + 1)

                w_nm = node.name + "_ct2conv_W"
                b_nm = node.name + "_ct2conv_b"
                mid_nm = node.name + "_ct2conv_out"
                arrays[w_nm] = w_new
                arrays[b_nm] = b_new
                out_nodes.append(
                    helper.make_node(
                        "Conv",
                        inputs=[node.input[0], w_nm, b_nm],
                        outputs=[mid_nm],
                        name=node.name + "_ct2conv",
                        kernel_shape=[3, 3],
                        pads=[1, 1, 1, 1],
                        strides=[1, 1],
                        dilations=[1, 1],
                        group=1,
                    )
                )
                out_nodes.append(
                    helper.make_node(
                        "DepthToSpace",
                        inputs=[mid_nm],
                        outputs=[final_out_name],
                        name=node.name + f"_d2s{out_bs}",
                        blocksize=out_bs,
                        mode="CRD",
                    )
                )
                continue
        out_nodes.append(node)
    return out_nodes, arrays


def _find_prelu_slope(sd: dict[str, np.ndarray], candidates: tuple[str, ...]) -> np.ndarray | None:
    for key in candidates:
        if key in sd:
            arr = sd[key].astype(np.float32)
            if arr.ndim == 1:
                return arr.reshape(arr.shape[0], 1, 1)
            return arr
    return None


def _make_act_node(
    helper,
    in_name: str,
    out_name: str,
    node_name: str,
    sd: dict[str, np.ndarray],
    inits: list,
    spec: RifeSpec,
    slope_candidates: tuple[str, ...],
):
    if spec.activation == "prelu":
        slope = _find_prelu_slope(sd, slope_candidates)
        if slope is not None:
            from onnx import numpy_helper

            s_name = node_name + "_slope"
            inits.append(numpy_helper.from_array(slope, s_name))
            return helper.make_node("PRelu", [in_name, s_name], [out_name], name=node_name)
    return helper.make_node(
        "LeakyRelu",
        [in_name],
        [out_name],
        name=node_name,
        alpha=float(spec.leaky_alpha),
    )


def _save_checked_onnx(graph, save_path: Path, opset: int = 16, ir_version: int = 8) -> Path:
    import onnx
    from onnx import helper

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = ir_version
    onnx.checker.check_model(model)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(save_path))
    return save_path


def export_state_dict_to_split_onnx(
    state_dict: dict[str, np.ndarray],
    out_dir: str | Path,
    *,
    spec: RifeSpec | None = None,
    force: bool = False,
) -> tuple[RifeSpec, dict[str, Path]]:
    """Directly synthesize optimized split pure-conv ONNX subgraphs from a RIFE ``state_dict``."""
    from onnx import TensorProto, helper, numpy_helper

    sd = _strip_module_prefix(state_dict)
    resolved_spec = spec or infer_spec_from_state_dict(sd)
    target_dir = Path(out_dir)
    out_paths = {
        role: target_dir / f"rife_{resolved_spec.name}_{role}_dyn.onnx"
        for role in resolved_spec.roles
    }
    stamp = target_dir / "_schema.json"
    if not force and stamp.is_file():
        try:
            meta = json.loads(stamp.read_text(encoding="utf-8"))
            if (
                int(meta.get("schema", 0)) == SUBGRAPH_SCHEMA
                and all(p.is_file() and p.stat().st_size > 1024 for p in out_paths.values())
            ):
                return resolved_spec, out_paths
        except (OSError, ValueError, TypeError):
            pass

    target_dir.mkdir(parents=True, exist_ok=True)

    # 1) encode subgraph (algebraically rewrites final ConvTranspose -> Conv(3x3) + DepthToSpace(2, CRD))
    enc_nodes = []
    enc_inits = []
    cur = "input"
    if resolved_spec.encode_kind == "seq2":
        # RIFE 4.7 / 4.8.1 / 4.9: Conv(3->c_mid, k=3, s=2, p=1) -> ConvT(c_mid->c_enc, k=4, s=2, p=1), no activation
        wk0, bk0 = "encode.0.weight", "encode.0.bias"
        enc_inits.append(numpy_helper.from_array(sd[wk0], wk0))
        enc_inits.append(numpy_helper.from_array(sd[bk0], bk0))
        enc_nodes.append(
            helper.make_node(
                "Conv",
                [cur, wk0, bk0],
                ["enc_c0"],
                name="/encode/seq0/Conv",
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
                strides=[2, 2],
                dilations=[1, 1],
                group=1,
            )
        )
        cur = "enc_c0"
        w3_ct = sd["encode.1.weight"]
        b3_ct = sd["encode.1.bias"]
    else:
        for idx, stride in ((0, 2), (1, 1), (2, 1)):
            wk = f"encode.cnn{idx}.weight"
            bk = f"encode.cnn{idx}.bias"
            enc_inits.append(numpy_helper.from_array(sd[wk], wk))
            enc_inits.append(numpy_helper.from_array(sd[bk], bk))
            conv_out = f"enc_c{idx}"
            enc_nodes.append(
                helper.make_node(
                    "Conv",
                    [cur, wk, bk],
                    [conv_out],
                    name=f"/encode/cnn{idx}/Conv",
                    kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1],
                    strides=[stride, stride],
                    dilations=[1, 1],
                    group=1,
                )
            )
            act_out = f"enc_a{idx}"
            enc_nodes.append(
                _make_act_node(
                    helper,
                    conv_out,
                    act_out,
                    f"/encode/relu_{idx}",
                    sd,
                    enc_inits,
                    resolved_spec,
                    (
                        f"encode.cnn{idx}.1.weight",
                        f"encode.relu{'' if idx == 0 else f'_{idx}'}.weight",
                        f"encode.relu{idx}.weight",
                        "encode.relu.weight",
                    ),
                )
            )
            cur = act_out

        w3_ct = sd["encode.cnn3.weight"]
        b3_ct = sd["encode.cnn3.bias"]
    w3_new, b3_new, bs = _ct4x4_s2_p1_to_conv3x3_d2s_weights(w3_ct, b3_ct, fuse_d2s2_crd=False)
    enc_inits.append(numpy_helper.from_array(w3_new, "encode.cnn3.ct2conv_W"))
    enc_inits.append(numpy_helper.from_array(b3_new, "encode.cnn3.ct2conv_b"))
    enc_nodes.append(
        helper.make_node(
            "Conv",
            [cur, "encode.cnn3.ct2conv_W", "encode.cnn3.ct2conv_b"],
            ["enc_ct2conv_out"],
            name="/encode/cnn3/ct2conv",
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            strides=[1, 1],
            dilations=[1, 1],
            group=1,
        )
    )
    enc_nodes.append(
        helper.make_node(
            "DepthToSpace",
            ["enc_ct2conv_out"],
            ["output"],
            name="/encode/cnn3/d2s2",
            blocksize=bs,
            mode="CRD",
        )
    )
    enc_graph = helper.make_graph(
        enc_nodes,
        out_paths["enc"].stem,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "H", "W"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, resolved_spec.c_enc, "H", "W"])],
        initializer=enc_inits,
    )
    _save_checked_onnx(enc_graph, out_paths["enc"])

    # 2) block0 .. block{N-1} subgraphs (rewritten Conv3x3+D2S4 lastconv; NHWC on full-res wide blocks)
    for k in range(resolved_spec.n_blocks):
        b_nodes = []
        b_inits = []
        in_ch = resolved_spec.block_in_channels(k)
        use_nhwc = resolved_spec.block_uses_nhwc_input(k)
        in_ch_pad = resolved_spec.block_in_channels_padded(k)
        out_ch = resolved_spec.block_out_channels(k)

        if use_nhwc:
            cur = f"b{k}_in_nchw"
            b_nodes.append(
                helper.make_node(
                    "Transpose",
                    ["input"],
                    [cur],
                    name=f"/block{k}/in_nhwc_to_nchw",
                    perm=[0, 3, 1, 2],
                )
            )
        else:
            cur = "input"

        # conv0: two stride-2 3x3 convolutions (pad first conv input channels to multiple of 8 with zeros)
        for j in range(2):
            wk = f"block{k}.conv0.{j}.0.weight"
            bk = f"block{k}.conv0.{j}.0.bias"
            w0 = sd[wk].astype(np.float32)
            if j == 0 and in_ch_pad > w0.shape[1]:
                w0_pad = np.zeros((w0.shape[0], in_ch_pad, w0.shape[2], w0.shape[3]), dtype=np.float32)
                w0_pad[:, : w0.shape[1], :, :] = w0
                w0 = w0_pad
            b_inits.append(numpy_helper.from_array(np.ascontiguousarray(w0), wk))
            b_inits.append(numpy_helper.from_array(sd[bk], bk))
            c_out = f"b{k}_c0_{j}"
            b_nodes.append(
                helper.make_node(
                    "Conv",
                    [cur, wk, bk],
                    [c_out],
                    name=f"/block{k}/conv0/conv0.{j}/Conv",
                    kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1],
                    strides=[2, 2],
                    dilations=[1, 1],
                    group=1,
                )
            )
            a_out = f"b{k}_a0_{j}"
            b_nodes.append(
                _make_act_node(
                    helper,
                    c_out,
                    a_out,
                    f"/block{k}/conv0/conv0.{j}/act",
                    sd,
                    b_inits,
                    resolved_spec,
                    (f"block{k}.conv0.{j}.1.weight",),
                )
            )
            cur = a_out

        # convblock: residual Conv(3x3) scaled by folded beta + Add + act
        cb_idx = 0
        while f"block{k}.convblock.{cb_idx}.conv.weight" in sd:
            wk = f"block{k}.convblock.{cb_idx}.conv.weight"
            bk = f"block{k}.convblock.{cb_idx}.conv.bias"
            betak = f"block{k}.convblock.{cb_idx}.beta"
            w_arr = sd[wk].astype(np.float32)
            b_arr = sd[bk].astype(np.float32)
            if betak in sd:
                scale = sd[betak].reshape(-1).astype(np.float32)
                w_arr = w_arr * scale[:, None, None, None]
                b_arr = b_arr * scale
            w_folded_name = f"b{k}.cb{cb_idx}.w_folded"
            b_folded_name = f"b{k}.cb{cb_idx}.b_folded"
            b_inits.append(numpy_helper.from_array(np.ascontiguousarray(w_arr), w_folded_name))
            b_inits.append(numpy_helper.from_array(np.ascontiguousarray(b_arr), b_folded_name))
            cb_conv_out = f"b{k}_cb{cb_idx}_c"
            cb_add_out = f"b{k}_cb{cb_idx}_add"
            cb_act_out = f"b{k}_cb{cb_idx}_a"
            b_nodes.append(
                helper.make_node(
                    "Conv",
                    [cur, w_folded_name, b_folded_name],
                    [cb_conv_out],
                    name=f"/block{k}/convblock/convblock.{cb_idx}/Conv",
                    kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1],
                    strides=[1, 1],
                    dilations=[1, 1],
                    group=1,
                )
            )
            b_nodes.append(
                helper.make_node(
                    "Add",
                    [cur, cb_conv_out],
                    [cb_add_out],
                    name=f"/block{k}/convblock/convblock.{cb_idx}/Add",
                )
            )
            b_nodes.append(
                _make_act_node(
                    helper,
                    cb_add_out,
                    cb_act_out,
                    f"/block{k}/convblock/convblock.{cb_idx}/act",
                    sd,
                    b_inits,
                    resolved_spec,
                    (f"block{k}.convblock.{cb_idx}.relu.weight",),
                )
            )
            cur = cb_act_out
            cb_idx += 1

        # lastconv: algebraically rewrite ConvTranspose(4x4, s=2, p=1) + D2S(2, CRD)
        # into Conv(3x3, s=1, p=1) + D2S(4, CRD), optionally pruned to 20 ch (5 final ch)
        lwk = f"block{k}.lastconv.0.weight"
        lbk = f"block{k}.lastconv.0.bias"
        lw = sd[lwk].astype(np.float32)
        lb = sd[lbk].astype(np.float32)
        if resolved_spec.should_prune_block(k):
            if lw.shape[1] < 20 or lb.shape[0] < 20:
                raise ValueError(f"block{k}.lastconv shape too small to prune: {lw.shape}")
            lw = np.ascontiguousarray(lw[:, :20, :, :])
            lb = np.ascontiguousarray(lb[:20])

        if lw.shape[1] % 4 == 0:
            lw_new, lb_new, out_bs = _ct4x4_s2_p1_to_conv3x3_d2s_weights(lw, lb, fuse_d2s2_crd=True)
            lw_name = f"b{k}.lastconv.ct2conv_W"
            lb_name = f"b{k}.lastconv.ct2conv_b"
            b_inits.append(numpy_helper.from_array(np.ascontiguousarray(lw_new), lw_name))
            b_inits.append(numpy_helper.from_array(np.ascontiguousarray(lb_new), lb_name))
            lc_out = f"b{k}_lc_conv"
            b_nodes.append(
                helper.make_node(
                    "Conv",
                    [cur, lw_name, lb_name],
                    [lc_out],
                    name=f"/block{k}/lastconv/lastconv.0/ct2conv",
                    kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1],
                    strides=[1, 1],
                    dilations=[1, 1],
                    group=1,
                )
            )
            b_nodes.append(
                helper.make_node(
                    "DepthToSpace",
                    [lc_out],
                    ["output"],
                    name=f"/block{k}/lastconv/lastconv.1/d2s{out_bs}",
                    blocksize=out_bs,
                    mode="CRD",
                )
            )
        else:
            lw_name = f"b{k}.lastconv.W"
            lb_name = f"b{k}.lastconv.b"
            b_inits.append(numpy_helper.from_array(lw, lw_name))
            b_inits.append(numpy_helper.from_array(lb, lb_name))
            lc_out = f"b{k}_lc_ct"
            b_nodes.append(
                helper.make_node(
                    "ConvTranspose",
                    [cur, lw_name, lb_name],
                    [lc_out],
                    name=f"/block{k}/lastconv/lastconv.0/ConvTranspose",
                    kernel_shape=[4, 4],
                    pads=[1, 1, 1, 1],
                    strides=[2, 2],
                    dilations=[1, 1],
                    group=1,
                )
            )
            b_nodes.append(
                helper.make_node(
                    "DepthToSpace",
                    [lc_out],
                    ["output"],
                    name=f"/block{k}/lastconv/lastconv.1/DepthToSpace",
                    blocksize=2,
                    mode="CRD",
                )
            )

        in_dims = [1, "H", "W", in_ch_pad] if use_nhwc else [1, in_ch, "H", "W"]
        b_graph = helper.make_graph(
            b_nodes,
            out_paths[f"b{k}"].stem,
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, in_dims)],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, out_ch, "H", "W"])],
            initializer=b_inits,
        )
        _save_checked_onnx(b_graph, out_paths[f"b{k}"])

    try:
        stamp.write_text(
            json.dumps(
                {
                    "schema": SUBGRAPH_SCHEMA,
                    "spec": {
                        "name": resolved_spec.name,
                        "c_enc": resolved_spec.c_enc,
                        "c_feat": resolved_spec.c_feat,
                        "scales": list(resolved_spec.scales),
                        "modulo": resolved_spec.modulo,
                        "prune_all_blocks": resolved_spec.prune_all_blocks,
                        "c_mid": resolved_spec.c_mid,
                        "n_convblocks": resolved_spec.n_convblocks,
                        "activation": resolved_spec.activation,
                        "leaky_alpha": resolved_spec.leaky_alpha,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass

    return resolved_spec, out_paths


def _infer_spec_from_onnx(model, name: str = "custom") -> RifeSpec:
    import onnx
    from onnx import numpy_helper

    nodes = list(model.graph.node)
    inits = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}

    enc_nodes = [n for n in nodes if n.name.startswith("/encode/")]
    if not enc_nodes:
        raise ValueError("Cannot locate /encode/ nodes in ONNX model.")
    last_enc_conv = next(
        (n for n in reversed(enc_nodes) if n.op_type in ("ConvTranspose", "Conv")), None
    )
    if last_enc_conv is None:
        raise ValueError("Cannot locate final /encode/ conv in ONNX model.")
    if last_enc_conv.op_type == "ConvTranspose":
        c_enc = int(inits[last_enc_conv.input[1]].shape[1])
    else:
        c_enc = int(inits[last_enc_conv.input[1]].shape[0])

    block_ids = sorted(
        {
            int(parts[1][5:])
            for n in nodes
            if n.name.startswith("/block") and (parts := n.name.split("/")) and parts[1][5:].isdigit()
        }
    )
    n_blocks = len(block_ids)
    if n_blocks == 0:
        raise ValueError("Cannot locate /block{k}/ nodes in ONNX model.")

    b1_first = next(
        (n for n in nodes if n.name.startswith("/block1/conv0/") and n.op_type == "Conv"), None
    )
    if b1_first is not None:
        b1_in = int(inits[b1_first.input[1]].shape[1])
        c_feat = max(0, b1_in - (12 + 2 * c_enc))
    else:
        c_feat = 0

    scales = tuple(2 ** (n_blocks - 1 - i) for i in range(n_blocks))
    modulo = 32 if n_blocks <= 4 else 64
    return RifeSpec(
        name=name,
        c_enc=c_enc,
        c_feat=c_feat,
        scales=scales,
        modulo=modulo,
        prune_all_blocks=(c_feat == 0),
    )


def _extract_sub_onnx(
    src_model,
    nodes,
    in_name: str,
    in_ch: int,
    out_name: str,
    out_ch: int,
    save_path: Path,
    init_overrides: dict | None = None,
    *,
    rewrite_deconv: bool = False,
    nhwc_in: bool = False,
    in_ch_pad: int | None = None,
) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    all_inits = {x.name: x for x in src_model.graph.initializer}
    if init_overrides:
        all_inits.update(init_overrides)

    raw_arrays = {nm: numpy_helper.to_array(proto) for nm, proto in all_inits.items()}
    opt_nodes, opt_arrays = fold_mul_into_conv(list(nodes), raw_arrays)
    if rewrite_deconv:
        opt_nodes, opt_arrays = rewrite_conv_transpose_to_conv_d2s(opt_nodes, opt_arrays)

    eff_in_ch = in_ch_pad if (in_ch_pad is not None and in_ch_pad >= in_ch) else in_ch
    if eff_in_ch > in_ch:
        for node in opt_nodes:
            if node.op_type == "Conv" and node.input and node.input[0] == in_name and node.input[1] in opt_arrays:
                w = opt_arrays[node.input[1]].astype(np.float32)
                if w.shape[1] < eff_in_ch:
                    w_pad = np.zeros((w.shape[0], eff_in_ch, w.shape[2], w.shape[3]), dtype=np.float32)
                    w_pad[:, : w.shape[1], :, :] = w
                    opt_arrays[node.input[1]] = w_pad

    if nhwc_in:
        nchw_in = in_name + "_nchw"
        rewired = []
        for node in opt_nodes:
            if in_name in node.input:
                n_copy = onnx.NodeProto()
                n_copy.CopyFrom(node)
                for idx_i, x_nm in enumerate(n_copy.input):
                    if x_nm == in_name:
                        n_copy.input[idx_i] = nchw_in
                rewired.append(n_copy)
            else:
                rewired.append(node)
        opt_nodes = [
            helper.make_node("Transpose", [in_name], [nchw_in], name=f"{save_path.stem}_nhwc_to_nchw", perm=[0, 3, 1, 2])
        ] + rewired

    used_inits = []
    seen: set[str] = set()
    for node in opt_nodes:
        for inp in node.input:
            if inp in opt_arrays and inp not in seen:
                if (
                    inp in all_inits
                    and inp not in (init_overrides or {})
                    and opt_arrays[inp] is raw_arrays[inp]
                ):
                    used_inits.append(all_inits[inp])
                else:
                    used_inits.append(numpy_helper.from_array(np.ascontiguousarray(opt_arrays[inp]), inp))
                seen.add(inp)

    in_dims = [1, "H", "W", eff_in_ch] if nhwc_in else [1, eff_in_ch, "H", "W"]
    inp_vi = helper.make_tensor_value_info(in_name, TensorProto.FLOAT, in_dims)
    out_vi = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, out_ch, "H", "W"])
    graph = helper.make_graph(opt_nodes, save_path.stem, [inp_vi], [out_vi], initializer=used_inits)
    sub = helper.make_model(graph, opset_imports=src_model.opset_import)
    sub.ir_version = src_model.ir_version
    onnx.checker.check_model(sub)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(sub, str(save_path))
    return save_path


def split_rife_onnx(
    src_onnx: str | Path,
    out_dir: str | Path,
    *,
    spec: RifeSpec | None = None,
    force: bool = False,
) -> tuple[RifeSpec, dict[str, Path]]:
    """Split a full RIFE ONNX model into optimized pure-conv dynamic subgraphs."""
    import onnx
    from onnx import numpy_helper

    src_path = Path(src_onnx)
    if not src_path.is_file():
        raise FileNotFoundError(f"RIFE source ONNX not found: {src_path}")

    target_dir = Path(out_dir)
    stamp = target_dir / "_schema.json"
    if not force and stamp.is_file():
        try:
            meta = json.loads(stamp.read_text(encoding="utf-8"))
            if int(meta.get("schema", 0)) == SUBGRAPH_SCHEMA:
                sp = RifeSpec(
                    **{
                        **meta["spec"],
                        "scales": tuple(meta["spec"]["scales"]),
                    }
                )
                out_paths = {
                    role: target_dir / f"rife_{sp.name}_{role}_dyn.onnx"
                    for role in sp.roles
                }
                if all(p.is_file() and p.stat().st_size > 1024 for p in out_paths.values()):
                    return sp, out_paths
        except (OSError, ValueError, TypeError, KeyError):
            pass

    model = onnx.load(str(src_path))
    resolved_spec = spec or _infer_spec_from_onnx(model, name=src_path.stem)
    out_paths = {
        role: target_dir / f"rife_{resolved_spec.name}_{role}_dyn.onnx"
        for role in resolved_spec.roles
    }

    nodes = list(model.graph.node)
    init_arrays = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}

    enc_nodes = [n for n in nodes if n.name.startswith("/encode/")]
    if not enc_nodes:
        raise RuntimeError(f"Could not locate /encode/ nodes in {src_path.name}")
    _extract_sub_onnx(
        model,
        enc_nodes,
        enc_nodes[0].input[0],
        3,
        enc_nodes[-1].output[0],
        resolved_spec.c_enc,
        out_paths["enc"],
        rewrite_deconv=True,
    )

    for k in range(resolved_spec.n_blocks):
        prefix_start = f"/block{k}/conv0/"
        prefix_block = f"/block{k}/"
        start_idx = next((i for i, n in enumerate(nodes) if n.name.startswith(prefix_start)), None)
        end_idx = next(
            (
                i
                for i, n in enumerate(nodes)
                if n.name.startswith(prefix_block) and n.op_type == "DepthToSpace"
            ),
            None,
        )
        if start_idx is None or end_idx is None or end_idx < start_idx:
            raise RuntimeError(f"Could not locate block{k} pure-conv range in {src_path.name}")
        sub_nodes = nodes[start_idx : end_idx + 1]

        overrides = None
        if resolved_spec.should_prune_block(k):
            conv_t = next((n for n in reversed(sub_nodes) if n.op_type == "ConvTranspose"), None)
            if conv_t is None or len(conv_t.input) < 3:
                raise RuntimeError(f"block{k} missing prunable lastconv ConvTranspose")
            w_name, b_name = conv_t.input[1], conv_t.input[2]
            w_arr = init_arrays[w_name]
            b_arr = init_arrays[b_name]
            if w_arr.shape[1] < 20 or b_arr.shape[0] < 20:
                raise RuntimeError(f"block{k} lastconv channels too small: {w_arr.shape}")
            overrides = {
                w_name: numpy_helper.from_array(w_arr[:, :20, :, :].copy(), w_name),
                b_name: numpy_helper.from_array(b_arr[:20].copy(), b_name),
            }

        use_nhwc = resolved_spec.block_uses_nhwc_input(k)
        _extract_sub_onnx(
            model,
            sub_nodes,
            sub_nodes[0].input[0],
            resolved_spec.block_in_channels(k),
            sub_nodes[-1].output[0],
            resolved_spec.block_out_channels(k),
            out_paths[f"b{k}"],
            init_overrides=overrides,
            rewrite_deconv=True,
            nhwc_in=use_nhwc,
            in_ch_pad=resolved_spec.block_in_channels_padded(k),
        )

    try:
        stamp.write_text(
            json.dumps(
                {
                    "schema": SUBGRAPH_SCHEMA,
                    "spec": {
                        "name": resolved_spec.name,
                        "c_enc": resolved_spec.c_enc,
                        "c_feat": resolved_spec.c_feat,
                        "scales": list(resolved_spec.scales),
                        "modulo": resolved_spec.modulo,
                        "prune_all_blocks": resolved_spec.prune_all_blocks,
                        "c_mid": resolved_spec.c_mid,
                        "n_convblocks": resolved_spec.n_convblocks,
                        "activation": resolved_spec.activation,
                        "leaky_alpha": resolved_spec.leaky_alpha,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass

    return resolved_spec, out_paths


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_weights_to_split_onnx(
    weights_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    spec: str | RifeSpec | None = None,
    force: bool = False,
) -> tuple[RifeSpec, dict[str, Path]]:
    """Convert any supported RIFE weights file (``.pth``, ``.pkl``, ``.safetensors``, ``.onnx``)
    into optimized split pure-conv ONNX subgraphs without PyTorch.
    """
    wpath = Path(weights_path).expanduser().resolve()
    if not wpath.is_file():
        raise FileNotFoundError(f"RIFE weights file not found: {wpath}")

    resolved_override = spec_for(spec) if spec is not None else None
    suffix = wpath.suffix.lower()

    if out_dir is None:
        digest = file_sha256(wpath)[:12]
        out_dir = Path.home() / ".cache" / "neo_rife" / "split_onnx" / f"{wpath.stem}_{digest}"
    target_dir = Path(out_dir)

    if suffix == ".onnx":
        return split_rife_onnx(wpath, target_dir, spec=resolved_override, force=force)
    if suffix == ".safetensors":
        sd = load_safetensors_state_dict(wpath)
        sp = resolved_override or infer_spec_from_state_dict(sd, name=wpath.stem)
        return export_state_dict_to_split_onnx(sd, target_dir, spec=sp, force=force)
    if suffix in (".pth", ".pkl", ".pt"):
        sd = load_pth_state_dict(wpath)
        sp = resolved_override or infer_spec_from_state_dict(sd, name=wpath.stem)
        return export_state_dict_to_split_onnx(sd, target_dir, spec=sp, force=force)

    raise ValueError(
        f"Unsupported weights format '{suffix}' for {wpath}. "
        "Expected one of: .pth, .pkl, .pt, .safetensors, .onnx"
    )
