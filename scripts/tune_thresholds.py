from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Подбор рабочего порога confidence для модели СИЗ")
    parser.add_argument("--weights", default="models/ppe_best.pt")
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split, verbose=False)

    # Массивы кривой F1 по порогам confidence (индекс 0..999 соответствует conf 0.000..1.000)
    f1_curve = metrics.box.f1_curve  # shape: (nc, 1000)
    px = metrics.box.px              # shape: (1000,)

    mean_f1 = f1_curve.mean(axis=0)
    best_idx = int(mean_f1.argmax())
    best_conf = float(px[best_idx])
    best_f1 = float(mean_f1[best_idx])

    lines = [
        "# Подбор рабочего порога уверенности (Confidence Threshold)",
        "",
        f"- **Модель:** `{args.weights}`",
        f"- **Сплит:** `{args.split}`",
        f"- **Оптимальный общий порог (максимум среднего F1):** `{best_conf:.3f}` (F1 = `{best_f1:.3f}`)",
        "",
        "| Порог (conf) | Средний F1 | F1 (goggles) | F1 (helmet) | F1 (vest) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        idx = min(int(thr * 1000), len(px) - 1)
        lines.append(
            f"| {thr:.2f} | {mean_f1[idx]:.3f} | {f1_curve[0, idx]:.3f} | {f1_curve[1, idx]:.3f} | {f1_curve[2, idx]:.3f} |"
        )

    report = "\n".join(lines) + "\n"
    print(report)

    out_path = Path("docs/experiments/ppe_exp1/threshold_tuning.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Отчёт сохранён в {out_path}")


if __name__ == "__main__":
    main()