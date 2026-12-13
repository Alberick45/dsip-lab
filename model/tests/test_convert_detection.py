"""BUSI and TBX11K converters on tiny synthetic datasets: no downloads."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from dsip.convert_detection import convert_busi, convert_tbx11k


def _img(path: Path, w: int = 120, h: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 90, np.uint8))


def _mask(path: Path, boxes, w: int = 120, h: int = 100) -> None:
    m = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        m[y1:y2, x1:x2] = 255
    cv2.imwrite(str(path), m)


def test_busi_masks_become_boxes(tmp_path):
    src = tmp_path / "Dataset_BUSI_with_GT"
    for i in range(1, 11):
        _img(src / "benign" / f"benign ({i}).png")
        _mask(src / "benign" / f"benign ({i})_mask.png", [(20, 30, 60, 70)])
    _img(src / "malignant" / "malignant (1).png")
    _mask(src / "malignant" / "malignant (1)_mask.png", [(10, 10, 30, 30)])
    _mask(src / "malignant" / "malignant (1)_mask_1.png", [(70, 50, 110, 90)])  # second lesion
    for i in range(1, 4):
        _img(src / "normal" / f"normal ({i}).png")

    out = tmp_path / "out"
    summary = convert_busi(src, out, seed=1)
    assert summary["classes"] == ["benign", "malignant"]
    assert yaml.safe_load((out / "data.yaml").read_text())["names"] == ["benign", "malignant"]

    labels = list(out.glob("*/labels/*.txt"))
    images = list(out.glob("*/images/*.png"))
    assert len(labels) == len(images) == 14
    lines = [ln for p in labels for ln in p.read_text().splitlines()]
    assert len(lines) == 12  # 10 benign + 2 malignant lesions; normal images are empty
    benign = next(ln for ln in lines if ln.startswith("0 "))
    cls, cx, cy, w, h = benign.split()
    # mask box x 20..60, y 30..70 in a 120 x 100 image
    assert (float(cx), float(cy), float(w), float(h)) == (round(40 / 120, 6), round(50 / 100, 6), round(40 / 120, 6), round(40 / 100, 6))
    assert sum(1 for p in labels if p.read_text() == "") == 3


def _xml(path: Path, filename: str, objs, w: int = 200, h: int = 200) -> None:
    body = "".join(
        f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
        for n, a, b, c, d in objs
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<annotation><filename>{filename}</filename><size><width>{w}</width><height>{h}</height></size>{body}</annotation>")


def test_tbx11k_xml_and_background(tmp_path):
    src = tmp_path / "TBX11K"
    for i in range(8):
        _img(src / "imgs" / "tb" / f"tb{i:04d}.png", 200, 200)
        _xml(src / "annotations" / "xml" / f"tb{i:04d}.xml", f"tb{i:04d}.png", [("ActiveTB" if i % 2 else "LatentTB", 20, 40, 120, 140)])
    for i in range(6):
        _img(src / "imgs" / "health" / f"h{i:04d}.png", 200, 200)

    for i in range(5):  # unlabelled official test images must never become background
        _img(src / "imgs" / "test" / f"x{i:04d}.png", 200, 200)

    out = tmp_path / "out"
    summary = convert_tbx11k(src, out, negatives=4, seed=2)
    assert not any(p.name.startswith("x0") for p in out.rglob("*.png"))
    assert summary["classes"] == ["ActiveTB", "LatentTB"]
    labels = list(out.glob("*/labels/*.txt"))
    assert len(labels) == 12  # 8 annotated + 4 sampled background
    boxes = [ln for p in labels for ln in p.read_text().splitlines()]
    assert len(boxes) == 8
    assert boxes[0].split()[1:] == ["0.350000", "0.450000", "0.500000", "0.500000"]
