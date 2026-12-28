import os
os.environ["MIOPEN_LOG_LEVEL"] = "3"

from collections import Counter
import numpy as np
import torch
import timm
import matplotlib.pyplot as plt
from torchvision import transforms
from medmnist import BloodMNIST
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

MODELS = [
    "mobilenetv3_small_100",
    "efficientnet_b0",
    "swin_tiny_patch4_window7_224",
]

CLASS_NAMES = [
    "basophil", "eosinophil", "erythroblast", "immature granulocytes",
    "lymphocyte", "monocyte", "neutrophil", "platelet"
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def swin_reshape_transform(tensor):
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2)
    b, n, c = tensor.shape
    h = w = int(n ** 0.5)
    return tensor.reshape(b, h, w, c).permute(0, 3, 1, 2)

def get_target_layer_and_transform(model_name, model):
    if "swin" in model_name:
        return [model.layers[-1].blocks[-1].norm1], swin_reshape_transform
    return [model.conv_head], None

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_true = np.load("results/mobilenetv3/y_true.npy")
    preds = {m: np.load(f"results/{m}_preds.npy") for m in MODELS}

    print("=== ERROR ANALYSIS SUMMARY (Test Set: 3,421 images) ===")
    wrong_sets = {}
    for m in MODELS:
        wrong_idx = np.where(preds[m] != y_true)[0]
        wrong_sets[m] = set(wrong_idx.tolist())
        pairs = Counter((CLASS_NAMES[y_true[i]], CLASS_NAMES[preds[m][i]]) for i in wrong_idx)
        top3 = ", ".join([f"{t}->{p} ({c})" for (t, p), c in pairs.most_common(3)])
        print(f"{m:<30} | Errors: {len(wrong_idx):2d} | Top confusions: {top3}")

    shared_errors = sorted(set.intersection(*wrong_sets.values()))
    print(f"\nImages misclassified by ALL 3 models: {len(shared_errors)}")
    print(f"Shared error indices: {shared_errors}")

    sample_indices = shared_errors[:4]
    if len(sample_indices) < 4:
        extra = [i for i in sorted(wrong_sets[MODELS[0]]) if i not in sample_indices]
        sample_indices += extra[: 4 - len(sample_indices)]

    raw_ds = BloodMNIST(split="test", transform=None, download=True, size=224)
    norm_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    loaded_models = {}
    cams = {}
    for m in MODELS:
        model = timm.create_model(m, pretrained=False, num_classes=8).to(device)
        model.load_state_dict(torch.load(f"results/{m}_best.pt", map_location=device, weights_only=True))
        model.eval()
        loaded_models[m] = model
        target_layers, reshape_tf = get_target_layer_and_transform(m, model)
        cams[m] = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_tf)

    # plot
    n_rows = len(sample_indices)
    fig, axes = plt.subplots(n_rows, len(MODELS) + 1, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(sample_indices):
        pil_img, label = raw_ds[idx]
        true_cls = int(label.item())
        rgb_img = np.array(pil_img, dtype=np.float32) / 255.0
        input_tensor = norm_tf(pil_img).unsqueeze(0).to(device)

        axes[row, 0].imshow(rgb_img)
        axes[row, 0].set_title(f"Idx {idx}\nTrue: {CLASS_NAMES[true_cls]}", fontsize=10, fontweight="bold")
        axes[row, 0].axis("off")

        for col, m in enumerate(MODELS, start=1):
            pred_cls = int(preds[m][idx])
            grayscale_cam = cams[m](input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_cls)])[0]
            vis = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            short_name = m.split("_")[0]
            axes[row, col].imshow(vis)
            axes[row, col].set_title(f"{short_name}\nPred: {CLASS_NAMES[pred_cls]}", fontsize=10)
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.savefig("results/gradcam_errors.png", dpi=200)
    print("\nSaved results/gradcam_errors.png")

if __name__ == "__main__":
    main()