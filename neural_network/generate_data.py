"""
Training data without ROS: elevation map, start and goal, RRT* path (NumPy), saved as
images1/mapN.png and images2/mapN.png like the ROS nodes.

    python generate_data.py --out ../data/train --samples 6000 [--terrain random] [--iterations 3000]
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SIZE = 64
RESOLUTION = 0.1
STEP = 0.3
ITERATIONS = 3000
GOAL_BIAS = 0.05
LENGTH_WEIGHT, ELEVATION_WEIGHT = 1.0, 10.0  # getBalancedObjective() in mapr_project.cpp
MIN_DISTANCE = 10
NEIGHBOURS_PATH = [(0, -1), (0, 1), (1, 0), (1, -1), (1, 1)]
NEIGHBOURS_POINT = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]


def fixed_terrain(seed=0):
    """Terrain of scripts/elevMap_create.py."""
    n = SIZE * SIZE
    rng = np.random.default_rng(seed)
    ranges = [2.111, 3.833, 4.73, 30.78, 6.58, 16.119, 8.3, 10.97, 70.12, 20.87, 80.9]
    sines = {0, 1, 3, 5, 6, 8, 9, 10}
    s = [np.sin(np.linspace(0.0, r, n)) if i in sines else np.cos(np.linspace(0.0, r, n))
         for i, r in enumerate(ranges)]
    noise = rng.normal(0, 2, n)

    a = (1 + noise) / 100 + s[0] * 2 + s[2] * 0.9 - s[5] + s[7] - s[6] * 1.2 + s[8] / 10
    b = (1 + noise) / 100 + s[1] * 1.3 + s[3] / 2 - s[4] + s[7] * 1.4 + s[9] / 1.2 + s[10] / 10
    b = b.reshape(SIZE, SIZE).T.reshape(-1)
    terrain = (a * 0.7 + b * 0.9 + (a - b) * 0.3 + 5.0) * 0.35
    return terrain.reshape(SIZE, SIZE)


def random_terrain(rng):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    terrain = np.zeros((SIZE, SIZE))
    for _ in range(rng.integers(3, 7)):
        fx, fy = rng.uniform(0.5, 4, 2)
        phase = rng.uniform(0, 2 * np.pi)
        terrain += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * (fx * xx + fy * yy) + phase)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)), (0, 0), sigmaX=4)
    return terrain + 2 * noise


def to_image(terrain):
    """Scale to 30..255 like elevMap_start_end.py."""
    t = (terrain - terrain.min()) / (terrain.max() - terrain.min())
    return np.uint8(np.round(t * (255 - 30) + 30))


def cell(value):
    return min(max(int(value / -RESOLUTION), 0), SIZE - 1)


class ElevationCost:
    """
    Objective of mapr_project.cpp: path length + 10 x integral of the elevation cost
    (z between the start and goal elevations, z^2 outside).
    """

    def __init__(self, elevation, start_z, goal_z):
        low, high = sorted((start_z, goal_z))
        inside = (elevation > low) & (elevation < high)
        self.cost_map = np.where(inside, elevation, elevation ** 2)

    def point_cost(self, xy):
        col = np.clip((xy[..., 0] / -RESOLUTION).astype(int), 0, SIZE - 1)
        row = np.clip((xy[..., 1] / -RESOLUTION).astype(int), 0, SIZE - 1)
        return self.cost_map[row, col]

    def edges(self, a, b):
        """Cost of straight motions a[i] -> b[i]."""
        a, b = np.atleast_2d(a), np.atleast_2d(b)
        length = np.linalg.norm(b - a, axis=1)
        steps = max(1, int(np.ceil(length.max() / (RESOLUTION / 2))))
        t = np.linspace(0, 1, steps + 1)[None, :, None]
        costs = self.point_cost(a[:, None, :] + (b - a)[:, None, :] * t)
        integral = ((costs[:, 1:] + costs[:, :-1]) / 2).mean(axis=1) * length
        return LENGTH_WEIGHT * length + ELEVATION_WEIGHT * integral


def plan(elevation, start, goal, rng, iterations=ITERATIONS, step=STEP):
    """RRT* from start to goal (cells (col, row)), returns states (x, y) in metres."""
    low, high = -SIZE * RESOLUTION, 0.0
    start_xy = np.array([-start[0] * RESOLUTION, -start[1] * RESOLUTION])
    goal_xy = np.array([-goal[0] * RESOLUTION, -goal[1] * RESOLUTION])
    cost_fn = ElevationCost(elevation, elevation[start[1], start[0]], elevation[goal[1], goal[0]])

    pos = np.empty((iterations + 1, 2))
    cost = np.empty(iterations + 1)
    parent = np.full(iterations + 1, -1)
    children = [[] for _ in range(iterations + 1)]
    pos[0], cost[0], n = start_xy, 0.0, 1
    best_goal_cost, best_goal_parent = np.inf, -1
    gamma = 2.0 * (1 + 1 / 2) ** 0.5 * ((high - low) ** 2 / np.pi) ** 0.5

    def propagate(node, delta):
        stack = list(children[node])
        while stack:
            child = stack.pop()
            cost[child] -= delta
            stack.extend(children[child])

    for _ in range(iterations):
        target = goal_xy if rng.random() < GOAL_BIAS else rng.uniform(low, high, 2)
        d = np.linalg.norm(pos[:n] - target, axis=1)
        nearest = int(np.argmin(d))
        direction = target - pos[nearest]
        dist = d[nearest]
        new = target if dist <= step else pos[nearest] + direction / dist * step
        if dist == 0:
            continue

        # choose parent
        radius = min(gamma * (np.log(n + 1) / (n + 1)) ** 0.5, 3 * step)
        d_new = np.linalg.norm(pos[:n] - new, axis=1)
        near = np.nonzero(d_new <= max(radius, d_new[nearest] + 1e-9))[0]
        edge = cost_fn.edges(pos[near], np.repeat(new[None], len(near), axis=0))
        through = cost[near] + edge
        k = int(np.argmin(through))
        node = n
        pos[node], cost[node], parent[node] = new, through[k], near[k]
        children[near[k]].append(node)
        n += 1

        # rewire
        rewire_edge = cost_fn.edges(np.repeat(new[None], len(near), axis=0), pos[near])
        improved = cost[node] + rewire_edge < cost[near] - 1e-9
        for j, new_cost in zip(near[improved], (cost[node] + rewire_edge)[improved]):
            if j == parent[node]:
                continue
            children[parent[j]].remove(j)
            parent[j] = node
            children[node].append(j)
            delta = cost[j] - new_cost
            cost[j] = new_cost
            propagate(j, delta)

        if np.linalg.norm(goal_xy - new) <= step:
            total = cost[node] + cost_fn.edges(new, goal_xy)[0]
            if total < best_goal_cost:
                best_goal_cost, best_goal_parent = total, node

    near_goal = np.nonzero(np.linalg.norm(pos[:n] - goal_xy, axis=1) <= step)[0]
    if len(near_goal) == 0:
        return None
    totals = cost[near_goal] + cost_fn.edges(pos[near_goal], np.repeat(goal_xy[None], len(near_goal), axis=0))
    node = int(near_goal[np.argmin(totals)])

    path = [goal_xy]
    while node != -1:
        path.append(pos[node])
        node = parent[node]
    return [tuple(p) for p in reversed(path)]


def draw_points(image, points):
    out = image.copy()
    for col, row in points:
        for dx, dy in NEIGHBOURS_POINT:
            if 0 <= col + dx < SIZE and 0 <= row + dy < SIZE:
                out[row + dy, col + dx] = 0
    return out


def draw_path(image, states):
    out = image.copy()
    cells = [(cell(x), cell(y)) for x, y in states]
    for col, row in cells:
        out[row, col] = 0
        for dx, dy in NEIGHBOURS_PATH:
            if 0 <= col + dx < SIZE and 0 <= row + dy < SIZE:
                out[row + dy, col + dx] = 0
    for a, b in zip(cells, cells[1:]):
        cv2.line(out, a, b, 0, 2)
    return out, cells


def random_start_goal(rng):
    while True:
        sx, ex, sy, ey = rng.integers(1, SIZE - 1, 4)
        if abs(sx - ex) + abs(sy - ey) > MIN_DISTANCE:
            return (int(sx), int(sy)), (int(ex), int(ey))


def make_sample(job):
    index, seed, terrain_kind, iterations, out_dir = job
    rng = np.random.default_rng(seed)
    terrain = fixed_terrain() if terrain_kind == "fixed" else random_terrain(rng)
    image = to_image(terrain)
    elevation = 1.0 + (image.astype(np.float64) - 30) / (255 - 30)

    for _ in range(5):
        start, goal = random_start_goal(rng)
        states = plan(elevation, start, goal, rng, iterations)
        if states:
            path_image, cells = draw_path(image, states)
            points_image = draw_points(image, [cells[0], cells[-1]])
            cv2.imwrite(str(out_dir / "images1" / f"map{index}.png"), points_image)
            cv2.imwrite(str(out_dir / "images2" / f"map{index}.png"), path_image)
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="../data/train", help="output folder (gets images1/ and images2/)")
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--start-index", type=int, default=1, help="number of the first mapN.png")
    parser.add_argument("--terrain", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--iterations", type=int, default=ITERATIONS, help="RRT* samples per path")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    (out_dir / "images1").mkdir(parents=True, exist_ok=True)
    (out_dir / "images2").mkdir(parents=True, exist_ok=True)

    seeds = np.random.SeedSequence(args.seed).spawn(args.samples)
    jobs = [(args.start_index + i, s, args.terrain, args.iterations, out_dir) for i, s in enumerate(seeds)]
    print(f"{args.samples} samples, {args.workers} workers")

    with Pool(args.workers) as pool:
        done = sum(tqdm(pool.imap_unordered(make_sample, jobs), total=len(jobs)))
    print(f"Saved {done} samples to {out_dir}/images1 and {out_dir}/images2")


if __name__ == "__main__":
    main()
