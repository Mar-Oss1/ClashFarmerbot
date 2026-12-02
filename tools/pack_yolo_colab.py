"""
tools/pack_yolo_colab.py
Empaqueta imágenes y etiquetas YOLO válidas en colab_bundle_yolo/coc_yolo_dataset.zip
con split train/val (80/20), data.yaml y reporte previo de calidad y distribución de clases.
"""
import argparse
import json
import os
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES = [
    "storage_gold",
    "storage_elixir",
    "storage_dark",
    "town_hall",
    "collector_gold",
    "collector_elixir",
    "collector_dark",
]


def inspect_and_collect_pairs(
    images_dir: Path,
    labels_dir: Path,
) -> tuple[list[tuple[Path, Path]], list[str], list[tuple[str, str]], Counter]:
    """Valida pares imagen/etiqueta, detecta .txt vacíos, cajas en zona 25s y cuenta clases."""
    valid_pairs: list[tuple[Path, Path]] = []
    empty_txts: list[str] = []
    timer_zone_hits: list[tuple[str, str]] = []
    class_counts: Counter = Counter()

    img_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    for img_path in img_files:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue

        raw_lines = [
            ln.strip()
            for ln in lbl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not raw_lines:
            empty_txts.append(lbl_path.name)
            continue

        valid_lines = 0
        for line in raw_lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(parts[0])
                cx = float(parts[1])
                cy = float(parts[2])
            except ValueError:
                continue

            if 0 <= cls_id < len(CLASS_NAMES):
                class_counts[cls_id] += 1
                valid_lines += 1

            # Zona superior-central donde aparece el contador de 25s / 30s
            if 0.40 <= cx <= 0.60 and cy <= 0.14:
                timer_zone_hits.append((lbl_path.name, line))

        if valid_lines > 0:
            valid_pairs.append((img_path, lbl_path))
        else:
            empty_txts.append(lbl_path.name)

    return valid_pairs, empty_txts, timer_zone_hits, class_counts


def build_data_yaml_text() -> str:
    """Genera el contenido de data.yaml con las 7 clases oficiales."""
    return (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {json.dumps(CLASS_NAMES)}\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Empaqueta dataset YOLO para Google Colab")
    parser.add_argument("--images", type=str, default="datasets/coc/images/raw", help="Directorio de imágenes")
    parser.add_argument("--labels", type=str, default="datasets/coc/labels/raw", help="Directorio de etiquetas .txt")
    parser.add_argument(
        "--out",
        type=str,
        default="colab_bundle_yolo/coc_yolo_dataset.zip",
        help="Ruta del archivo .zip de salida",
    )
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Proporción para validación (default: 0.20)")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para split reproducible")
    args = parser.parse_args()

    images_dir = Path(args.images)
    if not images_dir.is_absolute():
        images_dir = PROJECT_ROOT / images_dir
    labels_dir = Path(args.labels)
    if not labels_dir.is_absolute():
        labels_dir = PROJECT_ROOT / labels_dir
    out_zip = Path(args.out)
    if not out_zip.is_absolute():
        out_zip = PROJECT_ROOT / out_zip

    if not images_dir.is_dir() or not labels_dir.is_dir():
        print(f"Error: Directorio inválido ({images_dir} / {labels_dir})")
        sys.exit(1)

    valid_pairs, empty_txts, timer_hits, class_counts = inspect_and_collect_pairs(images_dir, labels_dir)

    print("=== CHEQUEO PREVIO DE ETIQUETAS ===")
    print(f"  Pares válidos (.png + .txt) : {len(valid_pairs)}")
    print(f"  Archivos .txt vacíos        : {len(empty_txts)} {empty_txts[:5]}")
    print(f"  Cajas en zona 25s (top-mid) : {len(timer_hits)}")
    for fname, line in timer_hits[:5]:
        print(f"    - {fname}: {line}")

    if not valid_pairs:
        print("Error: No se encontraron pares válidos para empaquetar.")
        sys.exit(1)

    shuffled = list(valid_pairs)
    random.Random(args.seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * args.val_ratio))) if len(shuffled) > 1 else 0
    val_pairs = shuffled[:val_count]
    train_pairs = shuffled[val_count:]

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.yaml", build_data_yaml_text())
        for split_name, pairs in (("train", train_pairs), ("val", val_pairs)):
            for img_path, lbl_path in pairs:
                zf.write(img_path, arcname=f"images/{split_name}/{img_path.name}")
                zf.write(lbl_path, arcname=f"labels/{split_name}/{lbl_path.name}")

    zip_mb = out_zip.stat().st_size / (1024 * 1024)
    print("\n=== RESUMEN DEL PAQUETE COLAB ===")
    print(f"  Archivo generado : {out_zip} ({zip_mb:.2f} MB)")
    print(f"  Total imágenes   : {len(valid_pairs)} (train={len(train_pairs)}, val={len(val_pairs)})")
    print("  Distribución por clase:")
    total_boxes = sum(class_counts.values())
    for idx, name in enumerate(CLASS_NAMES):
        print(f"    [{idx}] {name:<18}: {class_counts.get(idx, 0)}")
    print(f"  Total cajas      : {total_boxes}")


if __name__ == "__main__":
    main()
