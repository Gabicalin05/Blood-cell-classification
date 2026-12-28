import os
os.environ["MIOPEN_LOG_LEVEL"] = "3"

import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import timm
from sklearn.metrics import f1_score, balanced_accuracy_score
from tqdm import tqdm
from dataset import get_dataloaders

def set_seed(seed=67):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    start = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(y.squeeze().numpy())

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "ms_per_image": float(elapsed_ms / len(y_true)),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        help="mobilenetv3_small_100, efficientnet_b0, swin_tiny_patch4_window7_224")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    set_seed(42)
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {args.model} on {device} ({torch.cuda.get_device_name(0)})")

    train_loader, val_loader, test_loader = get_dataloaders(batch_size=args.batch_size)

    model = timm.create_model(args.model, pretrained=True, num_classes=8, drop_rate=0.3).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    ckpt_path = f"results/{args.model}_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.squeeze().long().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        val_res = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d} | Loss: {running_loss/len(train_loader):.4f} | "
              f"Val Macro-F1: {val_res['macro_f1']:.4f} | Val Bal-Acc: {val_res['balanced_acc']:.4f}")

        if val_res["macro_f1"] > best_f1:
            best_f1 = val_res["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1
            print(f"  No improvement ({epochs_no_improve}/{args.patience})")
            if epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}. Best Val Macro-F1: {best_f1:.4f} (epoch {best_epoch})")
                break

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    test_res = evaluate(model, test_loader, device)

    np.save("results/mobilenetv3/y_true.npy", test_res["y_true"])
    np.save(f"results/{args.model}_preds.npy", test_res["y_pred"])

    summary = {
        "model": args.model,
        "params_M": round(params_m, 2),
        "test_macro_f1": round(test_res["macro_f1"], 4),
        "test_balanced_acc": round(test_res["balanced_acc"], 4),
        "ms_per_image": round(test_res["ms_per_image"], 3),
    }
    with open(f"results/{args.model}_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTest Results:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()