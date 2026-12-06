"""Mazda CX-5 Gen1 TI parameter relationship graph, sensitivity sweeper, and sim-to-real validator.

Runs cleanly inside `starpilot-preflight:latest` (with `/starpilot` mounted) or locally for pure
graph/audit/rendering operations. Strictly privacy-safe: never reads or emits GPS coordinates,
LAN IPs, dongle IDs, VINs, or auth tokens.
"""
from __future__ import annotations

from pathlib import Path
import sys


def bootstrap_starpilot_paths(starpilot_root: str | Path | None = None) -> Path | None:
  """Ensure StarPilot preflight shim, opendbc, and msgq take precedence on sys.path."""
  candidates: list[Path] = []
  if starpilot_root is not None:
    candidates.append(Path(starpilot_root))
  candidates.extend([Path("/starpilot"), Path("F:/repos/starpilot")])

  for root in candidates:
    if (root / "openpilot" / "selfdrive" / "controls" / "lib" / "latcontrol_torque.py").is_file():
      paths = [
        root / "openpilot" / "starpilot" / "mazda_ti" / "preflight" / "shim_py",
        root,
        root / "opendbc_repo",
        root / "msgq_repo",
      ]
      for p in reversed(paths):
        if p.exists():
          sp = str(p)
          while sp in sys.path:
            sys.path.remove(sp)
          sys.path.insert(0, sp)
      # If `openpilot` was accidentally resolved from another repo (e.g. cwd=/work), re-resolve cleanly.
      existing = sys.modules.get("openpilot")
      if existing is not None:
        mod_file = str(getattr(existing, "__file__", "") or "")
        mod_paths = [str(x) for x in getattr(existing, "__path__", ()) or ()]
        root_str = str(root)
        if root_str not in mod_file and not any(root_str in mp for mp in mod_paths):
          for k in [name for name in list(sys.modules) if name == "openpilot" or name.startswith("openpilot.")]:
            sys.modules.pop(k, None)
      # Ensure StarPilot's preflight sitecustomize shims (_preflight_long_mpc, _preflight_ekf) are installed
      sc_path = root / "openpilot" / "starpilot" / "mazda_ti" / "preflight" / "shim_py" / "sitecustomize.py"
      if sc_path.is_file() and "_starpilot_preflight_sitecustomize" not in sys.modules:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_starpilot_preflight_sitecustomize", sc_path)
        if spec is not None and spec.loader is not None:
          mod = importlib.util.module_from_spec(spec)
          sys.modules["_starpilot_preflight_sitecustomize"] = mod
          spec.loader.exec_module(mod)
      return root
  return None
