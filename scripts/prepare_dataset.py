from __future__ import annotations

import argparse
import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_dataset")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_scene_id(stem: str) -> str:
    """Извлекает идентификатор сцены/ролика из имени файла (до '_frame' или последнего '_')."""
    if "_frame" in stem:
        return stem.split("_frame")[0]
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def validate_label(label_path: Path, num_classes: int = 2) -> tuple[bool, list[int]]:
    """Проверяет формат разметки YOLO и возвращает (валидность, список class_id)."""
    if not label_path.exists():
        # Отсутствие файла или пустой файл трактуем как hard negative (фон без объектов)
        return True, []

    classes: list[int] = []
    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        return True, []

    for line_idx, line in enumerate(content.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            logger.warning("%s (строка %d): ожидалось 5 значений, получено %d", label_path, line_idx, len(parts))
            return False, []
        try:
            cls_id = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            logger.warning("%s (строка %d): ошибка парсинга чисел", label_path, line_idx)
            return False, []

        if not (0 <= cls_id < num_classes):
            logger.warning("%s (строка %d): недопустимый class_id=%d", label_path, line_idx, cls_id)
            return False, []
        if any(not (0.0 <= c <= 1.0) for c in coords):
            logger.warning("%s (строка %d): координаты вне диапазона [0, 1]", label_path, line_idx)
            return False, []

        classes.append(cls_id)

    return True, classes


def split_dataset(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    if not raw_images_dir.exists():
        raise FileNotFoundError(f"Директория с исходными изображениями не найдена: {raw_images_dir}")

    scenes: dict[str, list[Path]] = defaultdict(list)
    total_valid = 0
    invalid_count = 0

    for img_path in sorted(raw_images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
        is_valid, _ = validate_label(lbl_path, num_classes=2)
        if not is_valid:
            invalid_count += 1
            continue
        scenes[get_scene_id(img_path.stem)].append(img_path)
        total_valid += 1

    if total_valid == 0:
        raise RuntimeError("Не найдено ни одного валидного изображения для разбиения.")

    scene_keys = list(scenes.keys())
    rng = random.Random(seed)
    rng.shuffle(scene_keys)

    n_scenes = len(scene_keys)
    n_train = max(1, int(n_scenes * train_ratio))
    n_val = max(1, int(n_scenes * val_ratio)) if n_scenes >= 3 else 0

    splits = {
        "train": scene_keys[:n_train],
        "val": scene_keys[n_train : n_train + n_val],
        "test": scene_keys[n_train + n_val :],
    }

    for split_name, keys in splits.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        img_count = 0
        hard_neg_count = 0
        class_counts: dict[int, int] = defaultdict(int)

        for key in keys:
            for img_path in scenes[key]:
                lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
                _, cls_list = validate_label(lbl_path)
                if not cls_list:
                    hard_neg_count += 1
                for cid in cls_list:
                    class_counts[cid] += 1

                shutil.copy2(img_path, img_out / img_path.name)
                dst_lbl = lbl_out / f"{img_path.stem}.txt"
                if lbl_path.exists():
                    shutil.copy2(lbl_path, dst_lbl)
                else:
                    dst_lbl.write_text("", encoding="utf-8")
                img_count += 1

        logger.info(
            "Split %-5s | Сцен: %d | Изображений: %d | Hard negatives: %d | Классы: %s",
            split_name,
            len(keys),
            img_count,
            hard_neg_count,
            dict(class_counts),
        )

    if invalid_count:
        logger.warning("Пропущено файлов с некорректной разметкой: %d", invalid_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Разделение датасета PPE по сценам (70/15/15)")
    parser.add_argument("--raw-images", type=Path, default=Path("datasets/raw/images"))
    parser.add_argument("--raw-labels", type=Path, default=Path("datasets/raw/labels"))
    parser.add_argument("--output", type=Path, default=Path("datasets/ppe"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_dataset(
        raw_images_dir=args.raw_images,
        raw_labels_dir=args.raw_labels,
        output_dir=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()