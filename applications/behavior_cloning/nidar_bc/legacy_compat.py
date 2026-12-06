"""Apply version-checked legacy Python 3.10 and NVIDIA discovery fixes."""
import argparse
import hashlib
from pathlib import Path

ORIGINAL_SHA = "1c4cd017b175ffc9a7ab817b354478c670443c7f7716d14349219b5ba310607c"
PATCHED_SHA = "278f3a8f5dd9331bd4c2e267fc48c83a967dce1bd69b157718e1ac0ca99bbf7c"
ROBOSUITE_ORIGINAL_SHA = "e1a3e096af559c3c0e0c68b860c84755e11aa9ff111f69f0418f96ffd786b732"
ROBOSUITE_PATCHED_SHA = "05637f12fd808008c7ebe56b987bf720f28fab137f0f66b420c1e62b937cdade"


def patch_known(path, original_sha, patched_sha, marker, replacement):
    before = path.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    if digest == patched_sha:
        return "Already patched"
    if digest != original_sha:
        raise ValueError("Unknown source; refusing to modify it")
    after = before.replace(marker, replacement, 1)
    if hashlib.sha256(after).hexdigest() != patched_sha:
        raise ValueError("Unexpected patch result")
    # This explicit command edits only the caller-specified vendor source.
    path.write_bytes(after)
    return "Patched " + path.name + "; simulator physics unchanged"


def patch_builder(root):
    marker = b"    docker_path = '/usr/local/nvidia/lib64'"
    addition = (b"    if exists('/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0'):\n"
                b"        return '/usr/lib/x86_64-linux-gnu'\n")
    return patch_known(Path(root)/"mujoco_py/builder.py", ORIGINAL_SHA, PATCHED_SHA, marker, addition+marker)


def patch_robosuite(root):
    return patch_known(Path(root)/"robosuite/models/arenas/multi_table_arena.py",
        ROBOSUITE_ORIGINAL_SHA, ROBOSUITE_PATCHED_SHA,
        b"from collections import Iterable", b"from collections.abc import Iterable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mujoco-py-root", type=Path, required=True)
    parser.add_argument("--robosuite-root", type=Path)
    args = parser.parse_args()
    print(patch_builder(args.mujoco_py_root))
    if args.robosuite_root is not None:
        print(patch_robosuite(args.robosuite_root))


if __name__ == "__main__":
    main()
