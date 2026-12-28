import os
os.environ["MIOPEN_LOG_LEVEL"] = "3"

import json
import numpy as np
import torch
import torch.nn.functional as F
import timm
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from medmnist import BloodMNIST
from dataset import get_dataloaders

MODELS = [
    "mobilenetv3_small_100",
    "efficientnet_b0",
    "swin_tiny_patch4_window7_224",
]
SHORT_NAMES = ["MobileNetV3-Small", "EfficientNet-B0", "Swin-Tiny"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]

CLASS_NAMES = [
    "Basophil", "Eosinophil", "Erythroblast", "Imm. Granulocyte",
    "Lymphocyte", "Monocyte", "Neutrophil", "Platelet"
]

def plot_class_distribution():
    train_ds = BloodMNIST(split="train", download=True, size=224)
    val_ds   = BloodMNIST(split="val",   download=True, size=224)
    test_ds  = BloodMNIST(split="test",  download=True, size=224)

    counts = {
        "Train": np.bincount(train_ds.labels.squeeze(), minlength=8),
        "Val":   np.bincount(val_ds.labels.squeeze(),   minlength=8),
        "Test":  np.bincount(test_ds.labels.squeeze(),  minlength=8),
    }

    x = np.arange(len(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, counts["Train"], label="Train", color="#4c72b0")
    ax.bar(x, counts["Val"],   bottom=counts["Train"], label="Val", color="#dd8452")
    ax.bar(x, counts["Test"],  bottom=counts["Train"] + counts["Val"], label="Test", color="#55a868")

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
    ax.set_ylabel("Number of Images")
    ax.set_title("BloodMNIST Class Distribution (17,092 Total Images)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("results/class_distribution.png", dpi=200)
    plt.close()
    print("Saved results/class_distribution.png")

def plot_per_class_f1():
    y_true = np.load("results/mobilenetv3/y_true.npy")
    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (m, name, color) in enumerate(zip(MODELS, SHORT_NAMES, COLORS)):
        y_pred = np.load(f"results/{m}_preds.npy")
        per_class_f1 = f1_score(y_true, y_pred, average=None)
        ax.bar(x + (i - 1) * width, per_class_f1, width, label=name, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
    ax.set_ylim(0.95, 1.005)
    ax.set_ylabel("F1-Score")
    ax.set_title("Per-Class F1-Score Comparison (Test Set)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("results/per_class_f1.png", dpi=200)
    plt.close()
    print("Saved results/per_class_f1.png")

@torch.no_grad()
def benchmark_gpu_latency(model, device, batch_size=64, runs=50):
    dummy = torch.randn(batch_size, 3, 224, 224, device=device)
    # warmup
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(dummy)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(runs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(dummy)
    end.record()
    torch.cuda.synchronize()

    total_ms = start.elapsed_time(end)
    return total_ms / (runs * batch_size)  # ms per image

@torch.no_grad()
def get_confidences(model, loader, device):
    confs, correct = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            probs = F.softmax(model(x).float(), dim=1)
        max_prob, pred = probs.max(dim=1)
        confs.append(max_prob.cpu().numpy())
        correct.append((pred.cpu().numpy() == y.squeeze().numpy()))
    return np.concatenate(confs), np.concatenate(correct)

def plot_efficiency_and_confidence():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(batch_size=64)

    params_list, f1_list, gpu_ms_list = [], [], []
    conf_data = {}

    for m, name in zip(MODELS, SHORT_NAMES):
        with open(f"results/{m}_metrics.json") as f:
            d = json.load(f)
        params_list.append(d["params_M"])
        f1_list.append(d["test_macro_f1"])

        model = timm.create_model(m, pretrained=False, num_classes=8).to(device)
        model.load_state_dict(torch.load(f"results/{m}_best.pt", map_location=device, weights_only=True))
        model.eval()

        gpu_ms = benchmark_gpu_latency(model, device)
        gpu_ms_list.append(gpu_ms)
        print(f"{name:<20} | Pure GPU Latency: {gpu_ms:.3f} ms/img")

        conf_data[name] = get_confidences(model, test_loader, device)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for name, p, f1, ms, c in zip(SHORT_NAMES, params_list, f1_list, gpu_ms_list, COLORS):
        ax1.scatter(p, f1, s=220, color=c, label=name, edgecolors="black", zorder=3)
        ax1.annotate(f"{name}\n({p}M, {f1:.4f})", (p, f1), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9)

        ax2.scatter(ms, f1, s=220, color=c, label=name, edgecolors="black", zorder=3)
        ax2.annotate(f"{name}\n({ms:.2f} ms)", (ms, f1), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9)

    ax1.set_xscale("log")
    ax1.set_xlabel("Parameters (Millions, log scale)")
    ax1.set_ylabel("Test Macro-F1")
    ax1.set_title("Model Size vs. Accuracy")
    ax1.set_ylim(0.987, 0.995)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xlabel("Pure GPU Inference Latency (ms/image, batch=64)")
    ax2.set_ylabel("Test Macro-F1")
    ax2.set_title("Inference Speed vs. Accuracy")
    ax2.set_ylim(0.987, 0.995)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("results/efficiency_tradeoff.png", dpi=200)
    plt.close()
    print("Saved results/efficiency_tradeoff.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, name in zip(axes, SHORT_NAMES):
        confs, correct = conf_data[name]
        ax.hist(confs[correct], bins=20, range=(0.3, 1.0), alpha=0.6, label="Correct", color="#2ca02c", density=True)
        ax.hist(confs[~correct], bins=20, range=(0.3, 1.0), alpha=0.7, label="Incorrect", color="#d62728", density=True)
        ax.set_title(f"{name}\nMean Err Conf: {confs[~correct].mean():.2f}")
        ax.set_xlabel("Predicted Probability (Confidence)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Density")
    plt.suptitle("Prediction Confidence: Correct vs. Misclassified Cells", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/confidence_calibration.png", dpi=200)
    plt.close()
    print("Saved results/confidence_calibration.png")

if __name__ == "__main__":
    plot_class_distribution()
    plot_per_class_f1()
    plot_efficiency_and_confidence()