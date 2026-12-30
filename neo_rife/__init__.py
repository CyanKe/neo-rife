"""Backwards-compatibility shim aliasing legacy ``neo_rife`` imports to ``neon_rife``."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

import neon_rife as _neon_rife
from neon_rife import *  # noqa: F401,F403
from neon_rife import __all__, __version__  # noqa: F401


class _NeonAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str):
        self._target_name = target_name
        self._saved: tuple | None = None

    def create_module(self, spec):
        mod = importlib.import_module(self._target_name)
        self._saved = (
            getattr(mod, "__spec__", None),
            getattr(mod, "__name__", None),
            getattr(mod, "__package__", None),
            getattr(mod, "__path__", None),
        )
        return mod

    def exec_module(self, module):
        # Restore canonical neon_rife.* module metadata after importlib._init_module_attrs
        if self._saved is not None:
            saved_spec, saved_name, saved_pkg, saved_path = self._saved
            if saved_spec is not None:
                module.__spec__ = saved_spec
            if saved_name is not None:
                module.__name__ = saved_name
            if saved_pkg is not None:
                module.__package__ = saved_pkg
            if saved_path is not None:
                module.__path__ = saved_path
        return None


class _NeonAliasFinder(importlib.abc.MetaPathFinder):
    _PREFIX = "neo_rife."

    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith(self._PREFIX) or fullname == "neo_rife.cli":
            return None
        target_name = "neon_rife." + fullname[len(self._PREFIX) :]
        real_spec = importlib.util.find_spec(target_name)
        if real_spec is None:
            return None
        is_pkg = real_spec.submodule_search_locations is not None
        spec = importlib.util.spec_from_loader(
            fullname,
            _NeonAliasLoader(target_name),
            is_package=is_pkg,
        )
        if spec is not None and is_pkg:
            spec.submodule_search_locations = []
        return spec


if not any(isinstance(f, _NeonAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _NeonAliasFinder())
