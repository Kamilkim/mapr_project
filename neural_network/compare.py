"""
U-Net vs RRT*: both the U-Net and a second RRT* run are scored against a reference RRT* path
(IoU, Dice, connectivity, path cost ratio and time per map).

    python compare.py --model runs/<model name>/u_net.pt [--samples 300] [--iterations 3000] [--publish]
"""
import argparse
import heapq
import json
import os
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import generate_data as gen
from train import DOC_DIR, bridge_path, device, path_metrics, threshold
from unet import Unet

import matplotlib.pyplot as plt

NEIGHBOURS_8 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def make_case(job):
    seed, terrain_kind, iterations = job
    rng = np.random.default_rng(seed)
    terrain = gen.fixed_terrain() if terrain_kind == "fixed" else gen.random_terrain(rng)
    image = gen.to_image(terrain)
    elevation = 1.0 + (image.astype(np.float64) - 30) / (255 - 30)

    for _ in range(5):
        start, goal = gen.random_start_goal(rng)
        reference = gen.plan(elevation, start, goal, rng, iterations)
        if not reference:
            continue
        t0 = time.perf_counter()
        second = gen.plan(elevation, start, goal, rng, iterations)
        rrt_time = time.perf_counter() - t0
        ref_image, cells = gen.draw_path(image, reference)
        points_image = gen.draw_points(image, [cells[0], cells[-1]])
        second_mask = gen.draw_path(image, second)[0] == 0 if second else np.zeros_like(image, bool)
        return {"image": image, "points_image": points_image, "elevation": elevation,
                "start": cells[0], "goal": cells[-1],
                "reference_mask": ref_image == 0, "rrt_mask": second_mask, "rrt_time": rrt_time}
    return None


def centre(row, col):
    return np.array([-(col + 0.5) * gen.RESOLUTION, -(row + 0.5) * gen.RESOLUTION])


def mask_path_cost(mask, start, goal, elevation):
    """Cost of the cheapest path from start to goal through the mask (Dijkstra), None if not connected."""
    (sc, sr), (gc, gr) = start, goal
    mask = mask.copy()
    mask[sr, sc] = mask[gr, gc] = True
    cost_fn = gen.ElevationCost(elevation, elevation[sr, sc], elevation[gr, gc])
    best = {(sr, sc): 0.0}
    queue = [(0.0, sr, sc)]
    while queue:
        cost, r, c = heapq.heappop(queue)
        if (r, c) == (gr, gc):
            return cost
        if cost > best[(r, c)]:
            continue
        nbrs = [(r + dr, c + dc) for dr, dc in NEIGHBOURS_8
                if 0 <= r + dr < gen.SIZE and 0 <= c + dc < gen.SIZE and mask[r + dr, c + dc]]
        if not nbrs:
            continue
        a = np.repeat(centre(r, c)[None], len(nbrs), axis=0)
        b = np.array([centre(nr, nc) for nr, nc in nbrs])
        for (nr, nc), edge in zip(nbrs, cost_fn.edges(a, b)):
            new = cost + edge
            if new < best.get((nr, nc), np.inf):
                best[(nr, nc)] = new
                heapq.heappush(queue, (new, nr, nc))
    return None


def score(mask, case, path=None):
    m = path_metrics(mask, case["reference_mask"], case["points_image"] / 255.0)
    ref_cost = mask_path_cost(case["reference_mask"], case["start"], case["goal"], case["elevation"])
    path = mask if path is None else path
    cost = mask_path_cost(path, case["start"], case["goal"], case["elevation"])
    m["cost_ratio"] = cost / ref_cost if cost is not None and ref_cost else None
    return m


def score_case(job):
    case, prob = job
    return score(case["rrt_mask"], case), score(prob > threshold, case, bridge_path(case["points_image"], prob))


def summarise(scores, times):
    ratios = [s["cost_ratio"] for s in scores if s["cost_ratio"] is not None]
    out = {key: float(np.mean([s[key] for s in scores])) for key in ["iou", "dice", "precision", "recall", "connected"]}
    out.update({"cost_ratio_median": float(np.median(ratios)) if ratios else None,
                "cost_ratio_mean": float(np.mean(ratios)) if ratios else None,
                "cost_ratio_p90": float(np.percentile(ratios, 90)) if ratios else None,
                "time_ms": float(np.median(times) * 1000)})
    return out


def predict(model, cases):
    """Path probabilities and forward-pass times (batch 1)."""
    x = torch.tensor(np.stack([c["points_image"] / 255.0 for c in cases]), dtype=torch.float32)[:, None]
    probs, times = [], []
    with torch.no_grad():
        for _ in range(5):  # warm-up
            model(x[:1].to(device))
        for i in range(len(x)):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            prob = torch.sigmoid(model(x[i:i + 1].to(device)))
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            probs.append(prob[0, 0].cpu().numpy())
    return probs, times


def plot_comparison(cases, rrt_scores, unet_scores, unet_probs, out_file, n=4):
    fig, axs = plt.subplots(n, 3, figsize=(7.8, 2.7 * n), squeeze=False)
    fig.suptitle("U-Net vs a second RRT* run (IoU against the reference RRT* path)", fontsize=11)
    for row in range(n):
        case = cases[row]
        panels = [("Reference RRT*", case["reference_mask"], None),
                  ("RRT*, 2nd run", case["rrt_mask"], rrt_scores[row]["iou"]),
                  ("U-Net", bridge_path(case["points_image"], unet_probs[row]), unet_scores[row]["iou"])]
        for col, (name, mask, iou) in enumerate(panels):
            img = case["image"].copy()
            img[mask] = 0
            axs[row, col].imshow(img, cmap="gray", vmin=0, vmax=255)
            axs[row, col].axis("off")
            axs[row, col].set_title(name if iou is None else f"{name}, IoU {iou:.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)
    print(f"Saved {out_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint, e.g. runs/<model name>/u_net.pt")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--terrain", choices=["fixed", "random"], default="fixed",
                        help="use the terrain the model was trained on")
    parser.add_argument("--iterations", type=int, default=gen.ITERATIONS,
                        help="RRT* samples per path (as used for the training data)")
    parser.add_argument("--seed", type=int, default=2, help="differs from the training (0) and test (1) seeds")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--publish", action="store_true", help="also copy the figure to doc/Comparison.png")
    args = parser.parse_args()

    print(f"Planning {args.samples} maps twice with RRT* ({args.workers} workers)...")
    seeds = np.random.SeedSequence(args.seed).spawn(args.samples)
    with Pool(args.workers) as pool:
        cases = [c for c in pool.map(make_case, [(s, args.terrain, args.iterations) for s in seeds]) if c]

        checkpoint = torch.load(args.model, map_location=device)
        model = Unet(first_filter_size=checkpoint["first_filter_size"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        unet_probs, unet_times = predict(model, cases)
        scores = pool.map(score_case, list(zip(cases, unet_probs)))
    rrt_scores, unet_scores = [s[0] for s in scores], [s[1] for s in scores]

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    result = {
        "model": str(Path(args.model).resolve()), "samples": len(cases), "terrain": args.terrain,
        "iterations": args.iterations, "seed": args.seed, "unet_device": device_name,
        "rrt_second_run": summarise(rrt_scores, [c["rrt_time"] for c in cases]),
        "unet": summarise(unet_scores, unet_times),
    }

    rows = [("IoU", "iou", "{:.3f}"), ("Dice", "dice", "{:.3f}"), ("Precision", "precision", "{:.3f}"),
            ("Recall", "recall", "{:.3f}"), ("Start-goal connected", "connected", "{:.1%}"),
            ("Cost ratio (median)", "cost_ratio_median", "{:.3f}"), ("Cost ratio (mean)", "cost_ratio_mean", "{:.3f}"),
            ("Cost ratio (90th pct.)", "cost_ratio_p90", "{:.3f}"),
            ("Time per map [ms]", "time_ms", "{:.1f}")]
    print(f"\n{len(cases)} maps, {args.terrain} terrain, RRT* {args.iterations} iterations")
    print(f"{'':24s}{'RRT* (2nd run)':>16s}{'U-Net':>12s}")
    for name, key, fmt in rows:
        a, b = result["rrt_second_run"][key], result["unet"][key]
        print(f"{name:24s}{(fmt.format(a) if a is not None else '-'):>16s}{(fmt.format(b) if b is not None else '-'):>12s}")
    print(f"RRT*: one CPU core. U-Net: {device_name}, batch 1.")

    run_dir = Path(args.model).resolve().parent
    (run_dir / "comparison.json").write_text(json.dumps(result, indent=2))
    plot_comparison(cases, rrt_scores, unet_scores, unet_probs, run_dir / "comparison.png", n=min(4, len(cases)))
    print(f"Saved {run_dir / 'comparison.json'}")
    if args.publish:
        shutil.copy(run_dir / "comparison.png", DOC_DIR / "Comparison.png")
        print(f"Figure copied to {DOC_DIR / 'Comparison.png'}")


if __name__ == "__main__":
    main()
