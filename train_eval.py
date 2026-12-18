"""Step 6+7: train 4 feature sets x 3 classifiers on clean data, test on clean + degraded sets.
Outputs: models/*.joblib, results/results.csv, results/timing.csv, results/rf_importance.csv, results/confusion/*.csv"""
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from features import FEATURE_NAMES, FEATURE_SETS
from degrade import DEGRADATIONS

CLASSIFIERS = {
    "SVM": lambda: SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=0),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "RF":  lambda: RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1),
}
for d in ("models", "results", "results/confusion"):
    Path(d).mkdir(parents=True, exist_ok=True)


def load(name):
    return pd.read_csv(Path("features") / name)


def make_pipe(cols, clf):
    return Pipeline([("sel", ColumnTransformer([("c", "passthrough", cols)])),
                     ("scale", StandardScaler()),
                     ("clf", clf)])


def evaluate(pipe, df, classes):
    """Failed segmentations count as wrong predictions."""
    ok = df.ok.values.astype(bool)
    pred = np.full(len(df), "FAIL", dtype=object)
    if ok.any():
        pred[ok] = pipe.predict(df.loc[ok, FEATURE_NAMES].values)
    acc = float((pred == df.label.values).mean())
    f1 = float(f1_score(df.label.values, pred, labels=classes, average="macro", zero_division=0))
    return acc, f1, float(1 - ok.mean()), pred


def main():
    train = load("train_clean.csv")
    train = train[train.ok.astype(bool)]
    classes = sorted(train.label.unique())
    Xtr, ytr = train[FEATURE_NAMES].values, train.label.values

    conditions = [("clean", 0, "test_clean.csv"), ("clean_subset", 0, "test_clean_subset.csv")]
    conditions += [(k, lv, f"test_{k}_{lv}.csv") for k, lvs in DEGRADATIONS.items() for lv in lvs]
    tests = {(k, lv): load(f) for k, lv, f in conditions if (Path("features") / f).exists()}

    rows, timing, imps = [], [], []
    for fs, cols in FEATURE_SETS.items():
        for cname, make_clf in CLASSIFIERS.items():
            pipe = make_pipe(cols, make_clf())
            t0 = time.time(); pipe.fit(Xtr, ytr); fit_s = time.time() - t0
            joblib.dump(pipe, f"models/{fs}_{cname}.joblib")

            for (kind, lv), df in tests.items():
                t0 = time.time()
                acc, f1, fail, pred = evaluate(pipe, df, classes)
                if kind == "clean":
                    timing.append((fs, cname, fit_s, (time.time() - t0) / len(df) * 1000))
                    pd.crosstab(df.label.values, pred).to_csv(f"results/confusion/{fs}_{cname}.csv")
                rows.append((fs, cname, kind, lv, acc, f1, fail))
            if cname == "RF":
                names = [FEATURE_NAMES[i] for i in cols]
                imps += [(fs, n, v) for n, v in zip(names, pipe.named_steps["clf"].feature_importances_)]
            clean_acc = [r[4] for r in rows if r[0] == fs and r[1] == cname and r[2] == "clean"][0]
            print(f"done {fs:8s} {cname:3s}  clean acc = {clean_acc:.4f}", flush=True)

    pd.DataFrame(rows, columns=["feature_set", "classifier", "degradation", "level",
                                "accuracy", "macro_f1", "seg_fail_rate"]).to_csv("results/results.csv", index=False)
    pd.DataFrame(timing, columns=["feature_set", "classifier", "fit_seconds",
                                  "inference_ms_per_image"]).to_csv("results/timing.csv", index=False)
    pd.DataFrame(imps, columns=["feature_set", "feature", "importance"]).to_csv("results/rf_importance.csv", index=False)
    print("Saved results/. Next: streamlit run app.py")


if __name__ == "__main__":
    main()
