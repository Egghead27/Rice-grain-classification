"""extract features for clean train/test and degraded test subsets -> features/*.csv
python extract_features.py          (full)
python extract_features.py --quick  (small sample)
"""
import argparse
from pathlib import Path
import cv2
import pandas as pd
from joblib import Parallel, delayed
from features import extract_features, FEATURE_NAMES
from degrade import DEGRADATIONS, apply_degradation

OUT = Path("features")


def one(path, kind=None, level=None):
    img = cv2.imread(path)
    if kind:
        img = apply_degradation(img, kind, level)
    vec, ok = extract_features(img)
    return [ok, *vec]


def run(df, out, kind=None, level=None):
    if out.exists():
        print("skip", out)
        return
    res = Parallel(n_jobs=-1, batch_size=32)(delayed(one)(p, kind, level) for p in df.filepath)
    d = pd.DataFrame(res, columns=["ok", *FEATURE_NAMES])
    d.insert(0, "label", df.label.values)
    d.insert(0, "filepath", df.filepath.values)
    d.to_csv(out, index=False)
    print(f"saved {out}  (segmentation failures: {(~d.ok).sum()}/{len(d)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n_deg", type=int, default=100, help="test images per class used for degraded sets")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    df = pd.read_csv("split.csv")
    train, test = df[df.split == "train"], df[df.split == "test"]
    n_deg = a.n_deg
    if a.quick:
        train = train.groupby("label").head(200)
        test = test.groupby("label").head(100)
        n_deg = 30
    deg_test = test.groupby("label").head(n_deg)

    run(train, OUT / "train_clean.csv")
    run(test, OUT / "test_clean.csv")
    run(deg_test, OUT / "test_clean_subset.csv")      # clean baseline on the SAME subset as degraded tests
    for kind, levels in DEGRADATIONS.items():
        for lv in levels:
            run(deg_test, OUT / f"test_{kind}_{lv}.csv", kind, lv)


if __name__ == "__main__":
    main()
