import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def read_classes_from_yaml(yaml_path: Path):
    names = []
    lines = yaml_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    in_names = False

    for line in lines:
        line = line.strip()
        if line.startswith("names:"):
            in_names = True
            if "[" in line and "]" in line:
                content = line[line.find("[")+1:line.find("]")]
                names = [x.strip().strip("'\"").lower() for x in content.split(",")]
                return names
            continue

        if in_names:
            if line.startswith("-"):
                names.append(line.replace("-", "").strip().strip("'\"").lower())
            else:
                break

    if not names:
        raise ValueError("Could not read class names from data.yaml")

    return names

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def copy_image(src: Path, dst_dir: Path):
    ensure_dir(dst_dir)
    dst = dst_dir / src.name
    if dst.exists():
        dst = dst_dir / f"{src.stem}_{src.stat().st_size}{src.suffix}"
    shutil.copy2(src, dst)

def label_to_class(label_path: Path, class_names):
    if not label_path.exists():
        return "normal"

    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return "normal"

    present = set()
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        idx = int(float(parts[0]))
        if 0 <= idx < len(class_names):
            present.add(class_names[idx])

    if "fire" in present:
        return "fire"
    if "smoke" in present:
        return "smoke"
    return "normal"

def process_split(yolo_root: Path, split: str, out_root: Path, class_names):
    images = yolo_root / split / "images"
    labels = yolo_root / split / "labels"
    out_split = "val" if split == "valid" else split

    for img in images.iterdir():
        if img.suffix.lower() not in IMG_EXTS:
            continue
        label = labels / (img.stem + ".txt")
        cls = label_to_class(label, class_names)
        copy_image(img, out_root / out_split / cls)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo_root", required=True)
    parser.add_argument("--out", default="dataset_cls")
    args = parser.parse_args()

    yolo_root = Path(args.yolo_root)
    yaml_path = yolo_root / "data.yaml"

    class_names = read_classes_from_yaml(yaml_path)
# Fix Roboflow case: names are ['0','1'] instead of real class names
    if class_names == ["0", "1"] or class_names == ["1", "0"]:
    # Default mapping: 0 = fire, 1 = smoke
      class_names = ["fire", "smoke"]

    print("✅ Classes:", class_names)

    out_root = Path(args.out)
    for s in ["train", "val", "test"]:
        for c in ["fire", "smoke", "normal"]:
            ensure_dir(out_root / s / c)

    process_split(yolo_root, "train", out_root, class_names)
    process_split(yolo_root, "valid", out_root, class_names)
    process_split(yolo_root, "test", out_root, class_names)

    print(f"✅ Dataset ready at: {out_root.resolve()}")

if __name__ == "__main__":
    main()
