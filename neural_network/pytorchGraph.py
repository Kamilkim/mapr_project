"""
Loss and metric curves of a training run: python pytorchGraph.py runs/<model name>
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def create_acc_loss_graph(run_dir):
    run_dir = Path(run_dir)
    epochs = read_csv(run_dir / "epoch_log.csv")
    if not epochs:
        return
    epoch_nr = [int(r["epoch"]) for r in epochs]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epoch_nr, [float(r["train_loss"]) for r in epochs], marker=".", label="train")
    ax.plot(epoch_nr, [float(r["val_loss"]) for r in epochs], marker=".", label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (BCE + Dice)")
    ax.set_title("Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "loss.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for key, label in [("val_iou", "IoU"), ("val_dice", "Dice"), ("val_precision", "precision"),
                       ("val_recall", "recall"), ("val_connected", "start-goal connected")]:
        ax.plot(epoch_nr, [float(r[key]) for r in epochs], marker=".", label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Validation metrics")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(run_dir / "metrics.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="run directory written by train.py, e.g. runs/model-1700000000")
    run = parser.parse_args().run_dir
    create_acc_loss_graph(run)
    print(f"Saved {Path(run) / 'loss.png'} and {Path(run) / 'metrics.png'}")
