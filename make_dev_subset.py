"""
make_dev_subset.py  --  cut a small development subset out of a DeepDTAGen
processed dataset so the training loop can be debugged on a laptop CPU.

Place this in the root of your DeepDTAGen clone (next to utils.py) and run:

    python make_dev_subset.py --inspect
    python make_dev_subset.py --source kiba_test --n 500 --out kiba_dev

Then point training.py at the 'kiba_dev' dataset instead of 'kiba_train'.

Needs only torch + torch_geometric (CPU build is fine). No GPU, no rdkit.
"""

import argparse
import os
import sys

import torch

from torch_compat import allow_geometric_unpickling

allow_geometric_unpickling()


def load_raw(path):
    """Load the .pt without assuming anything about its structure."""
    obj = torch.load(path, map_location="cpu")
    return obj


def describe(obj, indent=0):
    """Print the shape of whatever came out of torch.load."""
    pad = "  " * indent
    if isinstance(obj, tuple):
        print(f"{pad}tuple of {len(obj)}")
        for i, item in enumerate(obj):
            print(f"{pad}  [{i}]:")
            describe(item, indent + 2)
    elif isinstance(obj, dict):
        print(f"{pad}dict with {len(obj)} keys: {list(obj.keys())[:20]}")
        for k in list(obj.keys())[:5]:
            print(f"{pad}  {k!r}:")
            describe(obj[k], indent + 2)
    elif isinstance(obj, torch.Tensor):
        print(f"{pad}Tensor shape={tuple(obj.shape)} dtype={obj.dtype}")
    elif isinstance(obj, list):
        print(f"{pad}list of {len(obj)}")
        if obj:
            describe(obj[0], indent + 1)
    else:
        print(f"{pad}{type(obj).__name__}: {str(obj)[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data",
                    help="dataset root (default: data)")
    ap.add_argument("--source", default="kiba_test",
                    help="source dataset name, no .pt (default: kiba_test)")
    ap.add_argument("--out", default="kiba_dev",
                    help="output dataset name, no .pt (default: kiba_dev)")
    ap.add_argument("--n", type=int, default=500,
                    help="how many samples to keep (default: 500)")
    ap.add_argument("--inspect", action="store_true",
                    help="just print the file structure and exit")
    args = ap.parse_args()

    src_path = os.path.join(args.root, "processed", args.source + ".pt")
    if not os.path.exists(src_path):
        sys.exit(f"not found: {src_path}")

    size_mb = os.path.getsize(src_path) / 1e6
    print(f"source: {src_path}  ({size_mb:.0f} MB)")

    if args.inspect:
        print("\n--- raw structure ---")
        describe(load_raw(src_path))
        print("\n--- trying the repo's TestbedDataset ---")
        try:
            from utils import TestbedDataset
            ds = TestbedDataset(root=args.root, dataset=args.source)
            print(f"loaded OK, {len(ds)} samples")
            print("first sample:")
            print(ds[0])
        except Exception as e:
            print(f"TestbedDataset failed: {type(e).__name__}: {e}")
            print("(paste this output and I'll adapt the loader)")
        return

    # --- real subset path ---
    try:
        from utils import TestbedDataset
    except ImportError:
        sys.exit("run this from the repo root, next to utils.py")

    from torch_geometric.data import InMemoryDataset

    ds = TestbedDataset(root=args.root, dataset=args.source)
    total = len(ds)
    n = min(args.n, total)
    print(f"source has {total} samples, keeping {n}")

    # stride rather than head, so we sample across the whole file
    # (the file may be grouped by target; the head would be one protein)
    step = max(1, total // n)
    idx = list(range(0, total, step))[:n]
    subset = [ds[i] for i in idx]

    print(f"collating {len(subset)} samples...")
    data, slices = InMemoryDataset.collate(subset)

    out_path = os.path.join(args.root, "processed", args.out + ".pt")
    torch.save((data, slices), out_path)
    out_mb = os.path.getsize(out_path) / 1e6
    print(f"wrote {out_path}  ({out_mb:.1f} MB)")

    print("\nsanity check -- reloading:")
    check = TestbedDataset(root=args.root, dataset=args.out)
    print(f"  {len(check)} samples")
    print(f"  first: {check[0]}")


if __name__ == "__main__":
    main()
