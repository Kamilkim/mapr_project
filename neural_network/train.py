"""
Training and testing of the U-Net path planner.

    python train.py train --data training_data.npy [--publish]
    python train.py test --data testing_data.npy --model runs/<model name>/u_net.pt [--publish]
"""
import argparse
import csv
import heapq
import json
import shutil
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from hyperparameters import (batch_size, epochs, first_filter_size, learning_rate, lr_factor, lr_patience,
                             patience, seed, threshold, validation_percentage, weight_decay)
from pytorchGraph import create_acc_loss_graph
from unet import Unet

MODEL_NAME = f"model-{int(time.time())}"
DOC_DIR = Path(__file__).resolve().parent.parent / "doc"
RUNS_DIR = Path(__file__).resolve().parent / "runs"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_dataset(path):
    """Inputs and binary path masks, both (N, 1, 64, 64)."""
    dataset = np.load(path, allow_pickle=True)
    x = torch.from_numpy(np.asarray(dataset[:, 0], dtype=np.float32)).unsqueeze(1)
    path_y = np.asarray(dataset[:, 1], dtype=np.float32)
    y = torch.from_numpy((path_y == 0).astype(np.float32)).unsqueeze(1)
    return x, y


def endpoints(img00):
    """Start and goal marker centroids (row, col)."""
    n, _, _, centroids = cv2.connectedComponentsWithStats((img00 == 0).astype(np.uint8), connectivity=8)
    return [tuple(np.round(c[::-1]).astype(int)) for c in centroids[1:n]]


def dice_loss(logits, target, eps=1.0):
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def loss_func(logits, target, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    return bce + dice_loss(logits, target)


def path_metrics(pred_mask, true_mask, img00):
    """IoU, Dice, precision, recall and start-goal connectivity of one predicted path."""
    tp = np.logical_and(pred_mask, true_mask).sum()
    fp = np.logical_and(pred_mask, ~true_mask).sum()
    fn = np.logical_and(~pred_mask, true_mask).sum()
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    connected = 0.0
    points = endpoints(img00)
    if len(points) >= 2:
        _, labels = cv2.connectedComponents(pred_mask.astype(np.uint8), connectivity=8)
        start, goal = points[0], points[-1]
        connected = float(labels[start] != 0 and labels[start] == labels[goal])
    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall, "connected": connected}


def evaluate(model, x, y, pos_weight):
    model.eval()
    losses, metrics, probs = [], [], []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            batch_x, batch_y = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
            logits = model(batch_x)
            losses.append(loss_func(logits, batch_y, pos_weight).item() * len(batch_x))
            prob = torch.sigmoid(logits).cpu().numpy()[:, 0]
            probs.append(prob)
            for k in range(len(prob)):
                metrics.append(path_metrics(prob[k] > threshold, batch_y[k, 0].cpu().numpy() > 0.5,
                                            batch_x[k, 0].cpu().numpy()))
    mean = {key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]}
    mean["loss"] = float(np.sum(losses) / len(x))
    return mean, np.concatenate(probs)


def bridge_path(img00, img01, threshold=threshold):
    """Path mask with the start and goal, gaps bridged by the most probable route between them."""
    path = (img01 > threshold) | (img00 == 0)
    points = endpoints(img00)
    if len(points) < 2:
        return path
    start, goal = points[0], points[-1]
    cost = -np.log(np.clip(img01, 1e-4, 1.0))
    cost[path] = 0
    best, prev, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        c, (r, col) = heapq.heappop(queue)
        if (r, col) == goal:
            break
        if c > best[(r, col)]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                n = (r + dr, col + dc)
                if (dr or dc) and 0 <= n[0] < path.shape[0] and 0 <= n[1] < path.shape[1]:
                    new = c + cost[n] + 1e-3
                    if new < best.get(n, np.inf):
                        best[n], prev[n] = new, (r, col)
                        heapq.heappush(queue, (new, n))
    node = goal
    while node in prev:
        path[node] = True
        node = prev[node]
    return path


def filter_img(img00, img01, threshold=threshold):
    """Draw the predicted path on the map."""
    path = bridge_path(img00, img01, threshold)
    result = img00.copy()
    result[path] = 0
    return result


def to_uint8(img):
    return np.uint8(np.clip(img, 0, 1) * 255)


def plot_examples(x, y, probs, title, out_file, n=4):
    fig, axs = plt.subplots(n, 4, figsize=(10, 2.6 * n), squeeze=False)
    fig.suptitle(title, fontsize=14)
    headers = ["Start and goal", "RRT* path", "U-Net output", "U-Net path"]
    for row in range(n):
        img00 = to_uint8(x[row, 0].numpy())
        rrt = img00.copy()
        rrt[y[row, 0].numpy() > 0.5] = 0
        images = [img00, rrt, to_uint8(probs[row]), filter_img(img00, probs[row])]
        for col, img in enumerate(images):
            axs[row, col].imshow(img, cmap="gray", vmin=0, vmax=255)
            axs[row, col].axis("off")
            if row == 0:
                axs[row, col].set_title(headers[col])
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    print(f"Saved {out_file}")
    plt.close(fig)


def train_net(training_path, first_filter_size=first_filter_size, publish=False):
    torch.manual_seed(seed)
    x, y = load_dataset(training_path)
    run_dir = RUNS_DIR / MODEL_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(x)} samples, run {run_dir}, device {device}")

    order = torch.randperm(len(x))
    val_len = max(1, int(len(x) * validation_percentage))
    val_idx, train_idx = order[:val_len], order[val_len:]
    train_x, train_y, val_x, val_y = x[train_idx], y[train_idx], x[val_idx], y[val_idx]

    # sqrt of the class ratio, the full ratio makes the paths too thick
    pos_fraction = train_y.mean().item()
    pos_weight = torch.tensor(((1 - pos_fraction) / pos_fraction) ** 0.5, device=device)

    config = {"data": str(Path(training_path).resolve()), "samples": len(x), "train": len(train_x),
              "validation": len(val_x), "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate, "optimizer": "AdamW", "weight_decay": weight_decay,
              "first_filter_size": first_filter_size, "pos_weight": pos_weight.item(), "threshold": threshold,
              "patience": patience, "lr_factor": lr_factor, "lr_patience": lr_patience, "seed": seed, "device": str(device)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    u_net = Unet(first_filter_size=first_filter_size).to(device)
    # no weight decay on biases and BatchNorm
    decay = [p for p in u_net.parameters() if p.ndim > 1]
    no_decay = [p for p in u_net.parameters() if p.ndim <= 1]
    optimizer = optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=lr_factor, patience=lr_patience)

    model_path = run_dir / "u_net.pt"
    best_iou, epochs_without_improvement = -1.0, 0
    with open(run_dir / "epoch_log.csv", "w", newline="") as epoch_file:
        epoch_log = csv.writer(epoch_file)
        epoch_log.writerow(["epoch", "train_loss", "val_loss", "val_iou", "val_dice", "val_precision",
                            "val_recall", "val_connected", "lr"])

        for epoch in range(1, epochs + 1):
            u_net.train()
            perm = torch.randperm(len(train_x))
            running_loss = 0.0
            for i in tqdm(range(0, len(train_x), batch_size), desc=f"epoch {epoch}/{epochs}", leave=False):
                idx = perm[i:i + batch_size]
                batch_x, batch_y = train_x[idx].to(device), train_y[idx].to(device)

                optimizer.zero_grad()
                loss = loss_func(u_net(batch_x), batch_y, pos_weight)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(idx)

            train_loss = running_loss / len(train_x)
            val, _ = evaluate(u_net, val_x, val_y, pos_weight)
            scheduler.step(val["iou"])
            lr = optimizer.param_groups[0]["lr"]
            epoch_log.writerow([epoch, train_loss, val["loss"], val["iou"], val["dice"], val["precision"],
                                val["recall"], val["connected"], lr])
            epoch_file.flush()
            create_acc_loss_graph(run_dir)
            print(f"epoch {epoch:3d}  train loss {train_loss:.4f}  val loss {val['loss']:.4f}  "
                  f"IoU {val['iou']:.3f}  Dice {val['dice']:.3f}  connected {val['connected']:.2f}")

            if val["iou"] > best_iou:
                best_iou, epochs_without_improvement = val["iou"], 0
                torch.save({"state_dict": u_net.state_dict(), "first_filter_size": first_filter_size,
                            "epoch": epoch, "val_metrics": val}, model_path)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(f"No improvement for {patience} epochs, stopping.")
                    break

    checkpoint = torch.load(model_path, map_location=device)
    u_net.load_state_dict(checkpoint["state_dict"])
    _, probs = evaluate(u_net, val_x, val_y, pos_weight)
    plot_examples(val_x, val_y, probs, f"Validation, best epoch {checkpoint['epoch']}", run_dir / "validation.png",
                  n=min(4, len(val_x)))
    print(f"Best validation IoU {best_iou:.3f} (epoch {checkpoint['epoch']}). Run saved to {run_dir}")

    if publish:
        for src, dst in [("loss.png", "Loss_figure.png"), ("metrics.png", "Metrics_figure.png"),
                         ("validation.png", "Validation.png")]:
            shutil.copy(run_dir / src, DOC_DIR / dst)
        print(f"Figures copied to {DOC_DIR}")
    return run_dir


def test_net(dataset_path, unet_path, publish=False):
    x, y = load_dataset(dataset_path)
    checkpoint = torch.load(unet_path, map_location=device)
    u_net = Unet(first_filter_size=checkpoint["first_filter_size"]).to(device)
    u_net.load_state_dict(checkpoint["state_dict"])

    pos_fraction = y.mean().item()
    pos_weight = torch.tensor(((1 - pos_fraction) / pos_fraction) ** 0.5, device=device)
    metrics, probs = evaluate(u_net, x, y, pos_weight)

    print(f"Test set: {len(x)} samples")
    for key in ["iou", "dice", "precision", "recall", "connected"]:
        print(f"  {key:10s} {metrics[key]:.3f}")

    run_dir = Path(unet_path).resolve().parent
    (run_dir / "test_metrics.json").write_text(json.dumps({"data": str(Path(dataset_path).resolve()),
                                                           "samples": len(x), **metrics}, indent=2))
    plot_examples(x, y, probs, f"Test, {len(x)} samples", run_dir / "testing.png", n=min(4, len(x)))
    if publish:
        shutil.copy(run_dir / "testing.png", DOC_DIR / "Testing.png")
        print(f"Figure copied to {DOC_DIR / 'Testing.png'}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["train", "test"])
    parser.add_argument("--data", default="training_data.npy")
    parser.add_argument("--model", help="checkpoint to test, e.g. runs/<model name>/u_net.pt")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch", type=int, default=batch_size)
    parser.add_argument("--lr", type=float, default=learning_rate, help="initial learning rate")
    parser.add_argument("--filters", type=int, default=first_filter_size, help="filters in the first U-Net layer")
    parser.add_argument("--publish", action="store_true", help="also copy the figures to doc/ for the README")
    args = parser.parse_args()
    epochs, batch_size, learning_rate = args.epochs, args.batch, args.lr

    if args.mode == "train":
        train_net(args.data, first_filter_size=args.filters, publish=args.publish)
    else:
        if not args.model:
            parser.error("test mode needs --model runs/<model name>/u_net.pt")
        test_net(args.data, args.model, publish=args.publish)
