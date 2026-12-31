"""Zero-dependency RIFE 4.x model alias resolver and SHA-256 verified downloader.

Uses only the Python standard library (``urllib.request`` + ``hashlib``).
Third-party weights are never bundled in the package wheel; when a user passes
a built-in model alias such as ``"4.26"`` (the default), the corresponding
MIT-licensed Practical-RIFE ``.safetensors`` checkpoint is fetched once from
``Comfy-Org/frame_interpolation`` on Hugging Face, verified against its pinned
SHA-256 digest, and cached locally.

Environment variables:
* ``NEON_RIFE_WEIGHTS_DIR``: Override the local weights cache directory.
* ``NEON_RIFE_CACHE_DIR``: Override the root cache directory (default ``~/.cache/neon_rife``).
* ``HF_ENDPOINT``: Override the Hugging Face base URL (default ``https://huggingface.co``,
  e.g. ``https://hf-mirror.com``).
* ``NEON_RIFE_OFFLINE``: Set to ``1`` to disable automatic downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

from ._env import env_get

__all__ = [
    "DEFAULT_MODEL",
    "ModelAsset",
    "MODEL_REGISTRY",
    "canonical_model_name",
    "weights_cache_dir",
    "list_models",
    "download_model",
    "resolve_weights_path",
]

DEFAULT_MODEL = "4.26"
_DEFAULT_HF_ENDPOINT = "https://huggingface.co"
_DEFAULT_HF_REPO = "Comfy-Org/frame_interpolation"
_WEIGHT_EXTS = (".pth", ".pkl", ".safetensors", ".onnx", ".pt", ".ckpt")


@dataclass(frozen=True)
class ModelAsset:
    """Metadata and pinned integrity hash for an auto-downloadable RIFE checkpoint."""

    name: str
    filename: str
    repo: str
    repo_path: str
    size_bytes: int
    sha256: str
    description: str

    def url(self, hf_endpoint: str | None = None) -> str:
        base = (hf_endpoint or os.environ.get("HF_ENDPOINT") or _DEFAULT_HF_ENDPOINT).strip().rstrip("/")
        if not base:
            base = _DEFAULT_HF_ENDPOINT
        return f"{base}/{self.repo}/resolve/main/{self.repo_path}"


MODEL_REGISTRY: dict[str, ModelAsset] = {
    "4.26": ModelAsset(
        name="4.26",
        filename="rife_v4.26.safetensors",
        repo=_DEFAULT_HF_REPO,
        repo_path="frame_interpolation/rife_v4.26.safetensors",
        size_bytes=22_674_688,
        sha256="151874592c877740e5db11522f4514df569eeafb0a0fcb2696f16e9e8d317c94",
        description="Default balanced RIFE 4.26 (fastest 5-block model)",
    ),
    "4.26_heavy": ModelAsset(
        name="4.26_heavy",
        filename="rife_v4.26_heavy.safetensors",
        repo=_DEFAULT_HF_REPO,
        repo_path="frame_interpolation/rife_v4.26_heavy.safetensors",
        size_bytes=22_908_216,
        sha256="d2448f68503134b8c7c5430ce6032d6c76681a9a72f0ea8e0a56c7bee813482f",
        description="Wide-encoder RIFE 4.26 heavy (higher detail)",
    ),
    "4.25": ModelAsset(
        name="4.25",
        filename="rife_v4.25.safetensors",
        repo=_DEFAULT_HF_REPO,
        repo_path="frame_interpolation/rife_v4.25.safetensors",
        size_bytes=22_674_688,
        sha256="1505884b9bdae956795430d2a70f7e2317b2abd8f130f8cfdb35a5759f909481",
        description="Practical-RIFE 4.25 standard",
    ),
    "4.25_lite": ModelAsset(
        name="4.25_lite",
        filename="rife_v4.25_lite.safetensors",
        repo=_DEFAULT_HF_REPO,
        repo_path="frame_interpolation/rife_v4.25_lite.safetensors",
        size_bytes=22_506_384,
        sha256="e5e5fe0286d30708f4c36aa23639a38d3d7cd0c724922c66e6b04130ae12c6e4",
        description="Practical-RIFE 4.25 lite",
    ),
    "4.25_heavy": ModelAsset(
        name="4.25_heavy",
        filename="rife_v4.25_heavy.safetensors",
        repo=_DEFAULT_HF_REPO,
        repo_path="frame_interpolation/rife_v4.25_heavy.safetensors",
        size_bytes=86_669_816,
        sha256="40aa1838b91531f829caaac026f40d9d2e2f1eb12b65d1d6029a58ae4c703191",
        description="Practical-RIFE 4.25 heavy (high-capacity 287.5 GF)",
    ),
}

_COMPACT_ALIASES: dict[str, str] = {
    "default": DEFAULT_MODEL,
    "auto": DEFAULT_MODEL,
    "426": "4.26",
    "4.26": "4.26",
    "426heavy": "4.26_heavy",
    "4.26heavy": "4.26_heavy",
    "4.26_heavy": "4.26_heavy",
    "425": "4.25",
    "4.25": "4.25",
    "425lite": "4.25_lite",
    "4.25lite": "4.25_lite",
    "4.25_lite": "4.25_lite",
    "425heavy": "4.25_heavy",
    "4.25heavy": "4.25_heavy",
    "4.25_heavy": "4.25_heavy",
}


def canonical_model_name(name: str | Path) -> str | None:
    """Normalize a model alias (e.g. ``'4.26'``, ``'rife426'``, ``'v4.26_heavy'``).

    Returns ``None`` if ``name`` looks like a filesystem path or is not in
    :data:`MODEL_REGISTRY`.
    """
    raw = str(name).strip()
    if not raw:
        return None
    if "/" in raw or "\\" in raw:
        return None
    low = raw.lower()
    if any(low.endswith(ext) for ext in _WEIGHT_EXTS):
        return None
    if low in _COMPACT_ALIASES:
        return _COMPACT_ALIASES[low]
    s = re.sub(r"^rife[\s._-]*", "", low)
    s = re.sub(r"^v(?=\d)", "", s)
    s = s.replace("-", "_")
    if s in _COMPACT_ALIASES:
        return _COMPACT_ALIASES[s]
    s_compact = s.replace("_", "")
    return _COMPACT_ALIASES.get(s_compact)


def weights_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the directory used to cache downloaded RIFE weights."""
    override = env_get("WEIGHTS_DIR", "")
    if override:
        return Path(override).expanduser().resolve()
    if cache_dir is not None:
        return (Path(cache_dir).expanduser().resolve()) / "weights"
    root_env = env_get("CACHE_DIR", "")
    root = Path(root_env).expanduser().resolve() if root_env else (Path.home() / ".cache" / "neon_rife")
    return root / "weights"


def list_models(cache_dir: str | Path | None = None) -> list[dict[str, object]]:
    """Return metadata and cache status for every built-in downloadable model alias."""
    cdir = weights_cache_dir(cache_dir)
    out: list[dict[str, object]] = []
    for name, asset in MODEL_REGISTRY.items():
        dst = cdir / asset.filename
        cached = dst.is_file() and dst.stat().st_size == asset.size_bytes
        out.append(
            {
                "name": name,
                "filename": asset.filename,
                "size_mb": round(asset.size_bytes / (1024.0 * 1024.0), 1),
                "sha256": asset.sha256,
                "cached": cached,
                "cache_path": str(dst),
                "description": asset.description,
                "default": name == DEFAULT_MODEL,
            }
        )
    return out


def _is_offline() -> bool:
    return env_get("OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def download_model(
    model: str = DEFAULT_MODEL,
    *,
    cache_dir: str | Path | None = None,
    hf_endpoint: str | None = None,
    force: bool = False,
    quiet: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Download and SHA-256 verify a built-in Practical-RIFE ``.safetensors`` model."""
    alias = canonical_model_name(model)
    if alias is None:
        supported = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown auto-downloadable model {model!r}. Built-in aliases: {supported}. "
            "For other Practical-RIFE 4.x checkpoints (4.7..4.26_heavy), pass a local file path."
        )
    asset = MODEL_REGISTRY[alias]
    cdir = weights_cache_dir(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    dst = cdir / asset.filename

    if not force and dst.is_file() and dst.stat().st_size == asset.size_bytes:
        return dst.resolve()

    if _is_offline():
        raise FileNotFoundError(
            f"NeonRIFE offline mode (NEON_RIFE_OFFLINE=1) is enabled and cached weight is missing: {dst}\n"
            f"Download manually from {asset.url(hf_endpoint)} (or https://github.com/hzwer/Practical-RIFE) "
            f"and pass its path via -m / weights_path."
        )

    url = asset.url(hf_endpoint)
    part = cdir / f".{asset.filename}.{os.getpid()}.part"
    mb_total = asset.size_bytes / (1024.0 * 1024.0)
    if not quiet:
        print(
            f"[neon-rife] Downloading RIFE {asset.name} ({asset.filename}, {mb_total:.1f} MB) from {url} ...",
            file=sys.stderr,
            flush=True,
        )

    req = urllib.request.Request(url, headers={"User-Agent": "neon-rife/0.5.2"})
    h = hashlib.sha256()
    written = 0
    last_pct = -1
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as fh:
            total = int(resp.headers.get("Content-Length") or asset.size_bytes)
            while True:
                chunk = resp.read(512 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                h.update(chunk)
                written += len(chunk)
                if not quiet and total > 0:
                    pct = min(100, int(written * 100 // total))
                    if pct != last_pct and (pct % 5 == 0 or pct == 100):
                        last_pct = pct
                        print(
                            f"\r[neon-rife] Downloading {asset.name}: {pct:3d}% "
                            f"({written / (1024.0 * 1024.0):.1f}/{total / (1024.0 * 1024.0):.1f} MB)",
                            end="",
                            file=sys.stderr,
                            flush=True,
                        )
        if not quiet:
            print(file=sys.stderr, flush=True)

        digest = h.hexdigest()
        if digest != asset.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {asset.filename}: got {digest}, expected {asset.sha256}. "
                "The partial file has been removed."
            )
        os.replace(part, dst)
        return dst.resolve()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise FileNotFoundError(
            f"Failed to auto-download RIFE {asset.name} from {url}: {exc}\n"
            f"Tips: set HF_ENDPOINT=https://hf-mirror.com if Hugging Face is unreachable, "
            f"or download official Practical-RIFE weights from https://github.com/hzwer/Practical-RIFE "
            f"and pass the local file path."
        ) from exc
    except BaseException:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def resolve_weights_path(
    weights_or_model: str | Path = DEFAULT_MODEL,
    *,
    cache_dir: str | Path | None = None,
    auto_download: bool = True,
    quiet: bool = False,
) -> Path:
    """Resolve a local checkpoint path or built-in model alias (auto-downloading if needed)."""
    p = Path(weights_or_model).expanduser()
    if p.is_file():
        return p.resolve()

    alias = canonical_model_name(weights_or_model)
    if alias is not None:
        asset = MODEL_REGISTRY[alias]
        dst = weights_cache_dir(cache_dir) / asset.filename
        if dst.is_file() and dst.stat().st_size == asset.size_bytes:
            return dst.resolve()
        if auto_download:
            return download_model(alias, cache_dir=cache_dir, quiet=quiet)
        raise FileNotFoundError(
            f"Cached weights for model {alias!r} not found at {dst} (auto_download=False)."
        )

    supported = ", ".join(MODEL_REGISTRY.keys())
    raise FileNotFoundError(
        f"Weights file not found: {weights_or_model!r}. "
        f"Pass a local .pth/.pkl/.safetensors/.onnx file, or use a built-in auto-download alias "
        f"({supported})."
    )
