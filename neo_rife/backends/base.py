"""Abstract backend interface for NeoRIFE video frame interpolation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence


class VfiBackend(ABC):
    """Base contract implemented by hardware-specific NeoRIFE backends."""

    @abstractmethod
    def interpolate_pair(
        self,
        img0: Any,
        img1: Any,
        timesteps: float | Sequence[float] = 0.5,
        *,
        t_map: Any = None,
        out: Any = None,
        stream: int | None = None,
        cache_keys: tuple[int | None, int | None] | None = None,
    ) -> Any:
        """Interpolate one or more intermediate frames between ``img0`` and ``img1``."""

    @abstractmethod
    def frame_diff_l1(self, img0: Any, img1: Any, *, step: int = 8) -> float:
        """Compute normalized mean L1 difference in ``[0, 1]`` for scene-cut detection."""

    @abstractmethod
    def invalidate_cache(self) -> None:
        """Clear any cached encoder features (e.g. after a scene cut or resolution change)."""

    @abstractmethod
    def close(self) -> None:
        """Release all device allocations, graphs, and engine contexts."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
