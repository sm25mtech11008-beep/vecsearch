#!/usr/bin/env python
"""Download the real datasets into ``data/``.

    python scripts/fetch_data.py fashion-mnist

Fashion-MNIST is the interesting one for this repo: it is a standard
``ann-benchmarks`` dataset (784-d, euclidean), *and* every vector carries a
real class label. That combination is rare and is what makes a genuine
correlated-filter experiment possible -- the label is real metadata that is
really correlated with vector geometry, rather than a correlation dialled in
by hand.

The ``ann-benchmarks`` HDF5 distribution of Fashion-MNIST is deliberately not
used here: it ships vectors and ground truth but drops the class labels, which
are the whole point. These are the original Zalando idx files.

``data/`` is gitignored -- the downloads stay local.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

FASHION_MNIST_BASE = ("https://raw.githubusercontent.com/zalandoresearch/"
                      "fashion-mnist/master/data/fashion")

FASHION_MNIST_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  have  {os.path.basename(dest)} "
              f"({os.path.getsize(dest):,} bytes)")
        return
    print(f"  get   {os.path.basename(dest)} ... ", end="", flush=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as handle:
        handle.write(response.read())
    os.replace(tmp, dest)
    print(f"{os.path.getsize(dest):,} bytes")


def fetch_fashion_mnist(root: str) -> str:
    directory = os.path.join(root, "fashion-mnist")
    os.makedirs(directory, exist_ok=True)
    print(f"fashion-mnist -> {directory}")
    for name in FASHION_MNIST_FILES:
        _download(f"{FASHION_MNIST_BASE}/{name}", os.path.join(directory, name))
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?", default="fashion-mnist",
                        choices=["fashion-mnist"])
    parser.add_argument("--root", default="data", help="download directory")
    args = parser.parse_args(argv)

    directory = fetch_fashion_mnist(args.root)

    print("\nchecksums (sha256):")
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print(f"  {digest[:16]}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
