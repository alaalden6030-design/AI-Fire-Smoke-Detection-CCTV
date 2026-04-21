import random
from pathlib import Path
import numpy as np

def save_img(arr, path):
    from PIL import Image
    Image.fromarray(arr).save(path, quality=95)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="dataset_cls")
    parser.add_argument("--n_train", type=int, default=2000)
    parser.add_argument("--n_val", type=int, default=300)
    parser.add_argument("--n_test", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load CIFAR-10 automatically
    import tensorflow as tf
    (x_train, _), (x_test, _) = tf.keras.datasets.cifar10.load_data()

    X = np.concatenate([x_train, x_test], axis=0)
    idx = np.random.permutation(len(X))

    total = args.n_train + args.n_val + args.n_test
    X = X[idx[:total]]

    out_root = Path(args.out)
    splits = [
        ("train", args.n_train),
        ("val", args.n_val),
        ("test", args.n_test),
    ]

    pos = 0
    for split, n in splits:
        normal_dir = out_root / split / "normal"
        normal_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n):
            img = X[pos + i]
            save_img(img, normal_dir / f"normal_{split}_{i:05d}.jpg")
        pos += n

    print("✅ Normal images added successfully")
    for split, _ in splits:
        print(" -", out_root / split / "normal")

if __name__ == "__main__":
    main()
