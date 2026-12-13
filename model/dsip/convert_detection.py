"""Convert breast-ultrasound (BUSI) and tuberculosis (TBX11K) datasets into YOLO detection format.

Both write the same layout as ``dsip convert-bbbc041``, which ``dsip prepare`` reads::

    <out>/train|valid|test/images/*.png
    <out>/train|valid|test/labels/*.txt      one line per box: "class cx cy w h" (0-1)
    <out>/data.yaml                          class names

Images with no lesion (BUSI "normal", TBX11K healthy/sick-non-TB) get an empty label file,
which YOLO treats as background. They teach the model not to invent lesions.

BUSI has no boxes, only tumour masks, so each connected blob in a mask becomes one box.
The split is random per image because neither dataset ships patient IDs in its file names:
treat the scores as optimistic and say so in the report.
"""

from __future__ import annotations

import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

# an item is (image path, [(class index, x1, y1, x2, y2), ...], (width, height) the boxes refer to)
Item = tuple[Path, list[tuple[int, float, float, float, float]], tuple[int, int]]


def _reset(out: Path, overwrite: bool) -> None:
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} already has files: pass --overwrite to replace them")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def _write(items: list[Item], names: list[str], out: Path, val: float, test: float, seed: int) -> dict:
    items = sorted(items, key=lambda it: str(it[0]))
    random.Random(seed).shuffle(items)
    n_test, n_val = round(len(items) * test), round(len(items) * val)
    splits = {"test": items[:n_test], "valid": items[n_test:n_test + n_val], "train": items[n_test + n_val:]}
    summary: dict = {"classes": names}
    used: set[str] = set()
    for split, group in splits.items():
        counts: Counter = Counter()
        for img, boxes, (w, h) in group:
            stem = _safe(img.stem)
            while stem in used:
                stem += "_"
            used.add(stem)
            (out / split / "images").mkdir(parents=True, exist_ok=True)
            (out / split / "labels").mkdir(parents=True, exist_ok=True)
            data = cv2.imread(str(img), cv2.IMREAD_UNCHANGED)
            if data is None:
                raise ValueError(f"Cannot read image {img}")
            cv2.imwrite(str(out / split / "images" / f"{stem}.png"), data)
            lines = []
            for c, x1, y1, x2, y2 in boxes:
                x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
                y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                counts[names[c]] += 1
            (out / split / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        summary[split] = {"images": len(group), "boxes": dict(counts)}
    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": ".", "train": "train/images", "val": "valid/images", "test": "test/images", "names": names}, sort_keys=False),
        encoding="utf-8",
    )
    for split in ("train", "valid", "test"):
        print(f"  {split:5}: {summary[split]['images']} images, boxes {summary[split]['boxes']}")
    print(f"Wrote YOLO dataset to {out}  (classes: {names})")
    return summary


# ------------------------------------------------------------------ BUSI


def convert_busi(src: str | Path, out: str | Path = "data/raw/busi_yolo", val: float = 0.15, test: float = 0.15,
                 min_area: int = 100, seed: int = 0, overwrite: bool = False) -> dict:
    """BUSI (Dataset_BUSI_with_GT/{benign,malignant,normal}/"benign (1).png" + "benign (1)_mask.png").
    Masks of one image ("..._mask.png", "..._mask_1.png") are merged, then every blob >= min_area px is a box."""
    src, out = Path(src), Path(out)
    names = ["benign", "malignant"]
    items: list[Item] = []
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or "_mask" in p.stem:
            continue
        cls = p.parent.name.lower()
        if cls not in ("benign", "malignant", "normal"):
            continue
        boxes: list = []
        mask_files = sorted(p.parent.glob(f"{p.stem}_mask*{p.suffix}"))
        size = None
        if cls != "normal" and mask_files:
            merged = None
            for mf in mask_files:
                m = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
                merged = m if merged is None else np.maximum(merged, cv2.resize(m, merged.shape[::-1], interpolation=cv2.INTER_NEAREST))
            if merged is not None:
                size = (merged.shape[1], merged.shape[0])
                n, _, stats, _ = cv2.connectedComponentsWithStats((merged > 127).astype(np.uint8), connectivity=8)
                for i in range(1, n):
                    x, y, bw, bh, area = stats[i]
                    if area >= min_area:
                        boxes.append((names.index(cls), x, y, x + bw, y + bh))
        if size is None:
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            size = (im.shape[1], im.shape[0])
        items.append((p, boxes, size))
    if not items:
        raise ValueError(f"No BUSI images found under {src}. Expected folders benign/, malignant/, normal/")
    _reset(out, overwrite)
    print(f"BUSI: {len(items)} images ({sum(1 for it in items if not it[1])} without boxes)")
    return _write(items, names, out, val, test, seed)


# ------------------------------------------------------------------ TBX11K


def convert_tbx11k(src: str | Path, out: str | Path = "data/raw/tbx11k_yolo", val: float = 0.15, test: float = 0.15,
                   negatives: int = 1000, seed: int = 0, overwrite: bool = False) -> dict:
    """TBX11K: Pascal VOC .xml files with boxes for TB areas. The xml files and the images are found
    anywhere under ``src`` (matched by file name), so the exact folder layout does not matter.
    Class names come from the xml files. Up to ``negatives`` images with no xml (healthy or sick
    but not TB) are added as background. Images in a folder named ``test`` are skipped, because the
    official test labels are not public and those images can show TB."""
    src, out = Path(src), Path(out)
    images: dict[str, Path] = {}
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() in IMG_EXT:
            images.setdefault(p.stem, p)
    xmls = sorted(src.rglob("*.xml"))
    if not xmls:
        raise ValueError(f"No .xml annotation files found under {src}. Unzip the TBX11K download first.")
    parsed: list[tuple[str, tuple[int, int], list[tuple[str, float, float, float, float]]]] = []
    for x in xmls:
        root = ET.parse(x).getroot()
        sz = root.find("size")
        w, h = int(float(sz.findtext("width"))), int(float(sz.findtext("height")))
        objs = []
        for o in root.findall("object"):
            b = o.find("bndbox")
            objs.append((o.findtext("name", "").strip(), float(b.findtext("xmin")), float(b.findtext("ymin")),
                         float(b.findtext("xmax")), float(b.findtext("ymax"))))
        parsed.append((root.findtext("filename", x.name).rsplit(".", 1)[0] if root.findtext("filename") else x.stem, (w, h), objs))
    names = sorted({o[0] for _, _, objs in parsed for o in objs})
    if not names:
        raise ValueError("The xml files contain no objects, so there is nothing to detect")
    items: list[Item] = []
    annotated = set()
    for stem, (w, h), objs in parsed:
        img = images.get(stem)
        if img is None:
            continue
        annotated.add(stem)
        items.append((img, [(names.index(n), x1, y1, x2, y2) for n, x1, y1, x2, y2 in objs], (w, h)))
    # The official "test" folder has no public labels: some of its images show TB, so it must not become background.
    rest = [p for s, p in sorted(images.items()) if s not in annotated and p.parent.name.lower() != "test"]
    random.Random(seed).shuffle(rest)
    for p in rest[:negatives]:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is not None:
            items.append((p, [], (im.shape[1], im.shape[0])))
    if not items:
        raise ValueError("No image matched any xml file name")
    _reset(out, overwrite)
    print(f"TBX11K: {len(annotated)} annotated images + {len(items) - len(annotated)} background images, classes {names}")
    return _write(items, names, out, val, test, seed)
