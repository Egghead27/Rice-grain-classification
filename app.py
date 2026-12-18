"""Streamlit app: live demo + analysis dashboard.   Run:  streamlit run app.py"""
from pathlib import Path
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from degrade import DEGRADATIONS, apply_degradation
from features import FEATURE_SETS, extract_with_mask

st.set_page_config(page_title="Rice Variety Robustness", layout="wide")
CLASSIFIERS = ["SVM", "KNN", "RF"]
FS_ORDER = ["shape", "color", "texture", "combined"]


@st.cache_resource
def load_models(clf):
    return {fs: joblib.load(f"models/{fs}_{clf}.joblib") for fs in FS_ORDER}


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


st.title("Rice Variety Classification and Robustness to Image Degradation")
tab_demo, tab_an = st.tabs(["Demo", "Analysis"])

# ------------------------------------------------------------------ DEMO
with tab_demo:
    if not Path("models/combined_SVM.joblib").exists():
        st.error("No trained models found. Run extract_features.py and train_eval.py first.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    source = c1.radio("Image source", ["Random test image", "Upload"])
    clf_name = c2.selectbox("Classifier", CLASSIFIERS)
    kind = c3.selectbox("Degradation", ["none"] + list(DEGRADATIONS))
    level = c4.select_slider("Severity", options=DEGRADATIONS[kind]) if kind != "none" else None

    img, true_label = None, None
    if source == "Upload":
        f = st.file_uploader("Grain image (jpg/png)", type=["jpg", "jpeg", "png"])
        if f:
            img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
            img = cv2.resize(img, (250, 250))
    else:
        split = load_csv("split.csv")
        test = split[split.split == "test"]
        if st.button("New random image") or "row" not in st.session_state:
            st.session_state.row = test.sample(1).iloc[0].to_dict()
        row = st.session_state.row
        img, true_label = cv2.imread(row["filepath"]), row["label"]

    if img is not None:
        shown = apply_degradation(img, kind, level) if kind != "none" else img
        vec, ok, mask = extract_with_mask(shown)
        outline = shown.copy()
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outline, cnts, -1, (0, 255, 0), 2)

        i1, i2, i3, i4 = st.columns(4)
        i1.image(img, channels="BGR", caption="Original" + (f" (true: {true_label})" if true_label else ""))
        i2.image(shown, channels="BGR", caption="After degradation")
        i3.image(mask, caption="Mask")
        i4.image(outline, channels="BGR", caption="Outline")

        if not ok:
            st.warning("Segmentation failed on this image, so no features can be computed. "
                       "This counts as a wrong prediction in the experiments.")
        else:
            models = load_models(clf_name)
            rows, probs = [], {}
            for fs in FS_ORDER:
                p = models[fs].predict_proba(vec.reshape(1, -1))[0]
                classes = models[fs].classes_
                probs[fs] = p
                rows.append({"Feature set": fs, "Prediction": classes[p.argmax()],
                             "Confidence": f"{p.max():.1%}"})
            st.subheader(f"Predictions ({clf_name})")
            st.table(pd.DataFrame(rows))
            st.bar_chart(pd.DataFrame(probs, index=classes))
            with st.expander("Extracted features (39)"):
                from features import FEATURE_NAMES
                st.dataframe(pd.DataFrame({"feature": FEATURE_NAMES, "value": vec}), height=300)

# -------------------------------------------------------------- ANALYSIS
with tab_an:
    if not Path("results/results.csv").exists():
        st.warning("No results yet. Run train_eval.py first.")
        st.stop()
    res = load_csv("results/results.csv")

    st.subheader("1. Clean baseline (full test set)")
    clean = res[res.degradation == "clean"]
    st.dataframe(clean.pivot(index="feature_set", columns="classifier", values="accuracy")
                 .reindex(FS_ORDER).style.format("{:.4f}"))

    st.subheader("2. Accuracy vs degradation severity")
    a, b = st.columns(2)
    dkind = a.selectbox("Degradation type", list(DEGRADATIONS), key="dk")
    dclf = b.selectbox("Classifier", CLASSIFIERS, key="dc")
    base = res[(res.degradation == "clean_subset") & (res.classifier == dclf)].set_index("feature_set")
    sub = res[(res.degradation == dkind) & (res.classifier == dclf)]
    levels = DEGRADATIONS[dkind]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for fs in FS_ORDER:
        s = sub[sub.feature_set == fs].set_index("level").reindex(levels)
        ax[0].plot(["clean"] + [str(l) for l in levels], [base.loc[fs, "accuracy"]] + list(s.accuracy), marker="o", label=fs)
        ax[1].plot(["clean"] + [str(l) for l in levels], [base.loc[fs, "seg_fail_rate"]] + list(s.seg_fail_rate), marker="o", label=fs)
    ax[0].set_title(f"Accuracy under {dkind} ({dclf})"); ax[0].set_ylim(0, 1.02); ax[0].set_xlabel("severity"); ax[0].legend()
    ax[1].set_title("Segmentation failure rate"); ax[1].set_ylim(0, 1.02); ax[1].set_xlabel("severity")
    st.pyplot(fig)

    st.subheader("3. Accuracy drop at the most severe level (clean minus degraded)")
    rows = []
    for k, lvs in DEGRADATIONS.items():
        worst = res[(res.degradation == k)]
        for (fs, c), g in worst.groupby(["feature_set", "classifier"]):
            b0 = base_all = res[(res.degradation == "clean_subset") & (res.feature_set == fs) & (res.classifier == c)].accuracy.iloc[0]
            rows.append({"degradation": k, "model": f"{fs}-{c}", "drop": b0 - g.accuracy.min()})
    drop = pd.DataFrame(rows).pivot(index="model", columns="degradation", values="drop")
    st.dataframe(drop.style.format("{:.3f}").background_gradient(cmap="Reds", axis=None))

    st.subheader("4. Cost and feature importance")
    x, y = st.columns(2)
    x.dataframe(load_csv("results/timing.csv").style.format({"fit_seconds": "{:.1f}", "inference_ms_per_image": "{:.3f}"}))
    imp = load_csv("results/rf_importance.csv")
    imp = imp[imp.feature_set == "combined"].sort_values("importance").tail(12)
    f2, a2 = plt.subplots(figsize=(5, 3.6)); a2.barh(imp.feature, imp.importance); a2.set_title("Top RF features (combined)")
    y.pyplot(f2)

    st.subheader("5. Confusion matrix (clean test set)")
    p, q = st.columns(2)
    cfs = p.selectbox("Feature set", FS_ORDER, index=3, key="cf")
    ccl = q.selectbox("Classifier", CLASSIFIERS, key="cc")
    cm = pd.read_csv(f"results/confusion/{cfs}_{ccl}.csv", index_col=0)
    f3, a3 = plt.subplots(figsize=(5, 4))
    a3.imshow(cm.values, cmap="Blues"); a3.set_xticks(range(len(cm.columns)), cm.columns, rotation=45); a3.set_yticks(range(len(cm.index)), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            a3.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=8)
    a3.set_xlabel("predicted"); a3.set_ylabel("true")
    st.pyplot(f3)
