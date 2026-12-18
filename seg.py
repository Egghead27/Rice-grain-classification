import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from preprocessing import segment_grain

df = pd.read_csv("split_test.csv")
train = df[df.split == "train"].sample(300, random_state=0)

# --- Part 1: look at 6 images ---
fig, axes = plt.subplots(6, 3, figsize=(7, 14))
for i, row in enumerate(train.head(6).itertuples()):
    img = cv2.imread(row.filepath)
    gray, mask, ok = segment_grain(img)

    overlay = img.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    axes[i, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[i, 0].set_title(row.label)
    axes[i, 1].imshow(mask, cmap="gray");                    axes[i, 1].set_title(f"mask ok={ok}")
    axes[i, 2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)); axes[i, 2].set_title("outline")
    for a in axes[i]: a.axis("off")
plt.tight_layout()
plt.savefig("segmentation_check.png", dpi=120)
plt.show()

# --- Part 2: numbers over 300 images ---
results = []
for row in train.itertuples():
    img = cv2.imread(row.filepath)
    _, mask, ok = segment_grain(img)
    results.append((row.label, ok, int((mask > 0).sum())))

res = pd.DataFrame(results, columns=["label", "ok", "area"])
print("Failures:", (~res.ok).sum(), "of", len(res))
print(res.groupby("label").area.describe()[["count", "mean", "min", "max"]])