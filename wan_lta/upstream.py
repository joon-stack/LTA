"""Locate the vendored, unmodified minWM dependency without changing global installs."""

import json
from pathlib import Path
import sys

REVISION = "75322cc41e1d8386b32919a54a058d7841acbf90"
ROOT = Path(__file__).resolve().parents[1]
VENDORED = ROOT / "third_party/minWM"


def checkout_commit(path):
    """The commit third_party/UPSTREAM.json records for the vendored tree."""
    path = Path(path).resolve()
    for record in json.loads((ROOT / "third_party/UPSTREAM.json").read_text()):
        if (ROOT / record["path"]).resolve() == path:
            return record["commit"]
    return None


def enable_minwm():
    path = VENDORED.resolve()
    if not (path / "minwm/modeling/wan21/model.py").is_file():
        raise RuntimeError(f"minWM not found at {path}; the repo vendors it in third_party/minWM")
    revision = checkout_commit(path)
    if revision != REVISION:
        raise RuntimeError(f"minWM revision mismatch: {revision}; expected {REVISION}")
    if "minwm" in sys.modules:
        loaded = Path(sys.modules["minwm"].__file__).resolve()
        if not loaded.is_relative_to(path):
            raise RuntimeError(f"Another minWM is already imported: {loaded}")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path
