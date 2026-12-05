"""Portable files and restricted checkpoint I/O."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from packaging.version import Version


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def contained(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError("File escapes its dataset root")
    return path


def new_output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_modern_torch():
    import torch
    if Version(torch.__version__) < Version("2.6.0") or not hasattr(torch.serialization, "safe_globals"):
        raise RuntimeError("Checkpoint loading requires PyTorch >= 2.6; no unsafe fallback.")


def load_checkpoint(path):
    import torch
    require_modern_torch()
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(path, payload):
    import torch
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def policy_checkpoint(path, device="cpu"):
    import torch
    from .models import make_model
    value = load_checkpoint(path)
    if value.get("format") != "nidar-bc-v1":
        raise ValueError("Use import_weights for hash-verified legacy policy files.")
    net = make_model(value["method"])
    net.load_state_dict(value["state_dict"], strict=True)
    net.to(device).eval()
    for key in ("action_mean", "action_std"):
        array = value[key]
        if not isinstance(array, torch.Tensor) or tuple(array.shape) != (7,) or not bool(torch.isfinite(array).all()):
            raise ValueError("Invalid " + key)
    if not bool((value["action_std"] >= 1e-3).all()) or value["history"] != 8:
        raise ValueError("Invalid action scaling or history")
    return net, value
