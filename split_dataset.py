import argparse
import random
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path):
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]


def copy_files(files, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        out = dest / f.name
        if out.exists():
            out = dest / f"{f.stem}_{random.randint(1000,9999)}{f.suffix}"
        shutil.copy2(f, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Folder with class subfolders: fire/smoke/normal")
    ap.add_argument("--out", required=True, help="Output dataset folder")
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    src = Path(args.source)
    out = Path(args.out)
    classes = [p.name for p in src.iterdir() if p.is_dir()]
    if not classes:
        raise SystemExit("No class folders found in --source")

    for split in ["train", "val", "test"]:
        for c in classes:
            (out / split / c).mkdir(parents=True, exist_ok=True)

    for c in classes:
        imgs = list_images(src / c)
        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(n * args.train)
        n_val = int(n * args.val)
        train_files = imgs[:n_train]
        val_files = imgs[n_train:n_train + n_val]
        test_files = imgs[n_train + n_val:]

        copy_files(train_files, out / "train" / c)
        copy_files(val_files, out / "val" / c)
        copy_files(test_files, out / "test" / c)

        print(f"{c}: total={n} train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    print(f"Done. Output: {out}")


if __name__ == "__main__":
    main()
