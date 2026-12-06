"""Download the exact legacy Lift PH low-dimensional dataset from its provider."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

URL = "https://downloads.cs.stanford.edu/downloads/rt_benchmark/lift/ph/low_dim.hdf5"
SIZE = 18548952
SHA256 = "18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74"


def verify(path):
    path = Path(path)
    if path.stat().st_size != SIZE:
        raise ValueError("Dataset size mismatch; existing files are not overwritten")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024*1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Dataset SHA-256 mismatch; do not substitute a newer dataset")
    return dict(file=path.name, source_url=URL, bytes=SIZE, sha256=SHA256,
                dataset="robomimic_legacy_lift_ph_low_dim")


def download(path, check_only=False):
    path = Path(path)
    if path.exists():
        return verify(path)
    if check_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".part", delete=False) as target:
            temporary = Path(target.name)
            with urlopen(URL, timeout=60) as response:
                size = 0
                while True:
                    block = response.read(1024*1024)
                    if not block:
                        break
                    size += len(block)
                    if size > SIZE:
                        raise ValueError("Response exceeds the expected dataset size")
                    target.write(block)
        verify(temporary)
        # Hard-link promotion fails if another process has created the destination.
        os.link(temporary, path)
        return verify(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/lift_low_dim.hdf5"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(download(args.output, args.check_only), indent=2))


if __name__ == "__main__":
    main()
