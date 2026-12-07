from __future__ import annotations

import argparse
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning детектора СИЗ (helmet, vest)")
    parser.add_argument("--model", default="models/yolo11n.pt", help="Базовые веса")
    parser.add_argument("--data", default="configs/dataset.yaml", help="Конфиг датасета")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default="ppe_yolo11n_exp1", help="Имя эксперимента в runs/")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="runs/detect",
        name=args.name,
        seed=42,
    )


if __name__ == "__main__":
    main()