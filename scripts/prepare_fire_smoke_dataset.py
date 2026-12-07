from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
import cv2
import yaml
from roboflow import Roboflow


def normalize_split(src_img_dir: Path, src_lbl_dir: Path, dst_img_dir: Path, dst_lbl_dir: Path, class_map: dict[int, int]) -> int:
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for img_path in src_img_dir.glob("*.*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        new_lines: list[str] = []

        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                old_cls = int(parts[0])
                if old_cls in class_map:
                    parts[0] = str(class_map[old_cls])
                    new_lines.append(" ".join(parts))

        shutil.copy2(img_path, dst_img_dir / img_path.name)
        (dst_lbl_dir / f"{img_path.stem}.txt").write_text("\n".join(new_lines), encoding="utf-8")
        count += 1
    return count


def add_synthetic_hard_negatives(dst_img_dir: Path, dst_lbl_dir: Path, n_samples: int = 60) -> None:
    """Генерирует фоновые hard negatives (засветки, блики, градиентный туман/пар) с пустыми метками."""
    rng = np.random.default_rng(42)
    for i in range(n_samples):
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        if i % 3 == 0:
            # Имитация светлого тумана / пара (низкий контраст, серые/белые переходы)
            base = rng.integers(170, 235)
            noise = rng.normal(0, 18, (640, 640, 3))
            img = np.clip(base + noise, 0, 255).astype(np.uint8)
            img = cv2.GaussianBlur(img, (31, 31), 0)
        elif i % 3 == 1:
            # Имитация ярких ламп / фар / бликов на тёмном фоне
            img[:] = rng.integers(15, 45)
            for _ in range(rng.integers(2, 6)):
                cx, cy = int(rng.integers(80, 560)), int(rng.integers(80, 560))
                radius = int(rng.integers(20, 70))
                color = (int(rng.integers(200, 255)), int(rng.integers(220, 255)), 255)
                cv2.circle(img, (cx, cy), radius, color, -1)
            img = cv2.GaussianBlur(img, (41, 41), 0)
        else:
            # Имитация оранжево-жёлтой засветки (закат/лампа накаливания)
            img[:] = (rng.integers(10, 40), rng.integers(90, 160), rng.integers(200, 255))
            img = cv2.GaussianBlur(img, (51, 51), 0)

        name = f"hard_neg_{i:04d}"
        cv2.imwrite(str(dst_img_dir / f"{name}.jpg"), img)
        (dst_lbl_dir / f"{name}.txt").write_text("", encoding="utf-8")


def main() -> None:
    rf = Roboflow(api_key="ZAhxjyd1elFyGfF4iIeh")
    project = rf.workspace("aa-sufbf").project("fire-smoke-5o0ix")
    dataset = project.version(1).download("yolov11", location="raw_fire_smoke")

    raw_dir = Path(dataset.location)
    with open(raw_dir / "data.yaml", encoding="utf-8") as f:
        raw_yaml = yaml.safe_load(f)

    names = raw_yaml["names"]
    if isinstance(names, list):
        names_dict = {i: n.lower() for i, n in enumerate(names)}
    else:
        names_dict = {int(k): v.lower() for k, v in names.items()}
    print("Исходные классы датасета:", names_dict)

    class_map: dict[int, int] = {}
    for cls_id, cls_name in names_dict.items():
        if "fire" in cls_name:
            class_map[cls_id] = 0
        elif "smoke" in cls_name:
            class_map[cls_id] = 1

    out_dir = Path("datasets/fire_smoke")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    for split_src, split_dst in [("train", "train"), ("valid", "val"), ("test", "test")]:
        src_imgs = raw_dir / split_src / "images"
        src_lbls = raw_dir / split_src / "labels"
        if src_imgs.exists():
            n = normalize_split(src_imgs, src_lbls, out_dir / "images" / split_dst, out_dir / "labels" / split_dst, class_map)
            print(f"{split_dst}: {n} images")

    add_synthetic_hard_negatives(out_dir / "images" / "train", out_dir / "labels" / "train", n_samples=80)
    add_synthetic_hard_negatives(out_dir / "images" / "val", out_dir / "labels" / "val", n_samples=20)
    print("Hard negatives added.")


if __name__ == "__main__":
    main()