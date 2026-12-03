"""Fixed train / validation / test split (70 / 15 / 15, seed 0) of every dataset with a clean reference.

The old photos have no clean original, so they are not split: they are only a visual test.
The split is made from the file names, so it is the same on every computer.

Usage:  python src/splits.py      # prints the split and writes docs/data_splits.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VAL, TEST = 0.15, 0.15  # the rest (70 %) is for training

BSD68 = [f"test{i:03d}" for i in range(1, 69)]
DIV2K = [f"{i:04d}" for i in range(1, 901)]  # 0001-0800 train set + 0801-0900 valid set of DIV2K


def split(names, seed=0):
    names = sorted(names)
    order = np.random.default_rng(seed).permutation(len(names))
    n_test, n_val = round(len(names) * TEST), round(len(names) * VAL)
    pick = lambda idx: sorted(names[i] for i in idx)
    return {"train": pick(order[n_test + n_val:]), "val": pick(order[n_test:n_test + n_val]), "test": pick(order[:n_test])}


def film_names():
    return [f.stem for f in sorted((DATA / "film_scans/damaged").glob("*.jpg"))]


def all_splits():
    return {"bsd68": split(BSD68), "div2k": split(DIV2K), "film_scans": split(film_names())}


# ---------- paths of the files in one part of a split (missing files are skipped) ----------

def bsd68_files(part):
    return [p for n in all_splits()["bsd68"][part] if (p := DATA / "BSD68" / f"{n}.png").exists()]


def div2k_files(part):
    folder = lambda n: "DIV2K_train_HR" if int(n) <= 800 else "DIV2K_valid_HR"
    return [p for n in all_splits()["div2k"][part] if (p := DATA / folder(n) / f"{n}.png").exists()]


def film_pairs(part):
    """(damaged, expert-restored) file pairs."""
    return [(DATA / "film_scans/damaged" / f"{n}.jpg", DATA / "film_scans/restored" / f"{n}_restored.jpg")
            for n in all_splits()["film_scans"][part]]


def main():
    splits = all_splits()
    for name, s in splits.items():
        print(f"{name:11s} train {len(s['train']):4d} | val {len(s['val']):4d} | test {len(s['test']):4d}")
    out = ROOT / "docs/data_splits.json"
    out.write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")
    print("written", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
