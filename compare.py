import itertools, json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar

MODELS = [
    "mobilenetv3_small_100",
    "efficientnet_b0",
    "swin_tiny_patch4_window7_224",
]

y_true = np.load("results/mobilenetv3/y_true.npy")
preds = {m: np.load(f"results/{m}_preds.npy") for m in MODELS}

print("=== MODEL PERFORMANCE SUMMARY ===")
print(f"{'Model':<30} {'Params(M)':>10} {'Macro-F1':>10} {'Bal-Acc':>10} {'ms/img':>10}")
for m in MODELS:
    with open(f"results/{m}_metrics.json") as f:
        d = json.load(f)
    print(f"{d['model']:<30} {d['params_M']:>10.2f} {d['test_macro_f1']:>10.4f} "
          f"{d['test_balanced_acc']:>10.4f} {d['ms_per_image']:>10.3f}")

print("\n=== PAIRWISE McNEMAR'S TEST (Bonferroni alpha = 0.05 / 3 = 0.0167) ===")
for m1, m2 in itertools.combinations(MODELS, 2):
    c1 = (preds[m1] == y_true)
    c2 = (preds[m2] == y_true)
    table = [
        [int(np.sum(c1 & c2)),  int(np.sum(c1 & ~c2))],
        [int(np.sum(~c1 & c2)), int(np.sum(~c1 & ~c2))],
    ]
    res = mcnemar(table, exact=False, correction=True)
    sig = "SIGNIFICANT" if res.pvalue < (0.05 / 3) else "Not significant"
    print(f"{m1} vs {m2}: stat={res.statistic:.3f}, p={res.pvalue:.5f} -> {sig}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, m in zip(axes, MODELS):
    cm = confusion_matrix(y_true, preds[m], normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(m)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=200)
print("\nSaved results/confusion_matrices.png")