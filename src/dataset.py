"""PlantVillage loading and a leakage-free train/val/test split.

Data leakage = (nearly) the same picture appearing in both training and testing,
which makes test scores look better than they are. PlantVillage photographed many
leaves several times, so we split by *leaf group*, never by single image.

Run:  python -m src.dataset
"""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from torch.utils.data import Dataset

from src.labels import parse_class_name
from src.preprocessing import load_image

ROOT = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT / "dataset" / "PlantVillage-Dataset"
DATA_DIR = REPO_DIR / "raw" / "color"
LEAF_MAP = REPO_DIR / "leaf-map.json"
SPLITS_CSV = ROOT / "dataset" / "splits.csv"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
# The official leaf map files this class under the name of its leaf symptom.
LEAF_MAP_ALIASES = {"Apple___Black_rot": "Apple_Frogeye Spot"}


def group_keys(class_name: str, filename: str, leaf_map: dict) -> list[str]:
    """Return the id(s) of the physical leaf shown in this photo."""
    name = filename.rsplit(".", 1)[0].split("___", 1)[-1].strip()
    name = re.sub(r"\s+copy(\s+\d+)?$", "", name, flags=re.IGNORECASE)

    wanted = LEAF_MAP_ALIASES.get(class_name, class_name)
    official = [v for v in leaf_map.get(name.lower(), []) if v.split(":::")[0] == wanted]
    if official:
        return [f"{class_name}|{v}" for v in official]
    # "GH_HL Leaf 259.1" and "GH_HL Leaf 259.2" are the same leaf.
    match = re.match(r"^(.*?)\s*Leaf\s*(\d+)", name, flags=re.IGNORECASE)
    if match:
        return [f"{class_name}|{match[1].lower()}|leaf{match[2]}"]
    # No leaf information: keep consecutive shot numbers together, to be cautious.
    match = re.match(r"^(.*?)(\d+)$", name)
    if match:
        return [f"{class_name}|{match[1].strip().lower()}|block{int(match[2]) // 10}"]
    return [f"{class_name}|{name.lower()}"]


def find_groups(data_dir: Path, leaf_map: dict) -> dict[str, list[list[str]]]:
    """class name -> list of groups; a group is a list of relative image paths.

    Images sharing a leaf id OR identical file contents are merged (union-find).
    """
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    images = []
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            relative = f"{class_dir.name}/{path.name}"
            for key in group_keys(class_dir.name, path.name, leaf_map):
                union(relative, key)
            union(relative, "md5:" + hashlib.md5(path.read_bytes()).hexdigest())
            images.append(relative)

    groups = defaultdict(list)
    for relative in images:
        groups[find(relative)].append(relative)
    by_class = defaultdict(list)
    for members in groups.values():
        by_class[members[0].split("/")[0]].append(members)
    return dict(by_class)


def split_groups(by_class: dict, seed: int = 42) -> list[dict]:
    """Stratified split: every class is divided ~70/15/15, whole groups at a time."""
    rng = random.Random(seed)
    rows = []
    for class_name in sorted(by_class):
        groups = sorted(by_class[class_name])
        rng.shuffle(groups)
        total = sum(map(len, groups))
        done = 0
        for group_id, group in enumerate(groups):
            middle = (done + len(group) / 2) / total
            if middle < RATIOS["train"]:
                split = "train"
            elif middle < RATIOS["train"] + RATIOS["val"]:
                split = "val"
            else:
                split = "test"
            done += len(group)
            rows += [{"path": p, "class": class_name, "group": f"{class_name}#{group_id}", "split": split}
                     for p in group]
    return rows


def read_splits(path: Path = SPLITS_CSV) -> tuple[list[dict], list[str]]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run:  python -m src.dataset")
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows, sorted({row["class"] for row in rows})


class PlantVillageDataset(Dataset):
    """Returns (image tensor, class index) for one split."""

    def __init__(self, split: str, transform, data_dir: Path = DATA_DIR, limit: int | None = None):
        rows, self.classes = read_splits()
        self.rows = [r for r in rows if r["split"] == split]
        if limit:  # small random subset for quick trial runs
            self.rows = random.Random(0).sample(self.rows, min(limit, len(self.rows)))
        self.transform = transform
        self.data_dir = data_dir
        self.class_to_index = {name: i for i, name in enumerate(self.classes)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = load_image(self.data_dir / row["path"])
        return self.transform(image), self.class_to_index[row["class"]]


def main():
    parser = argparse.ArgumentParser(description="Create the train/val/test split")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--leaf-map", type=Path, default=LEAF_MAP)
    args = parser.parse_args()
    if not args.data_dir.exists():
        raise SystemExit(f"Dataset not found at {args.data_dir}. See README > Dataset setup.")
    leaf_map = json.loads(args.leaf_map.read_text()) if args.leaf_map.exists() else {}
    rows = split_groups(find_groups(args.data_dir, leaf_map))

    SPLITS_CSV.parent.mkdir(exist_ok=True)
    with open(SPLITS_CSV, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "class", "group", "split"])
        writer.writeheader()
        writer.writerows(rows)

    classes = sorted({r["class"] for r in rows})
    print(f"{len(rows)} images, {len(classes)} classes, {len({parse_class_name(c)[0] for c in classes})} plants")
    for split in RATIOS:
        part = [r for r in rows if r["split"] == split]
        print(f"  {split:5s}: {len(part):6d} images, {len({r['group'] for r in part}):6d} leaf groups, "
              f"{len({r['class'] for r in part})} classes")


if __name__ == "__main__":
    main()
