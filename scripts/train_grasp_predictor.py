"""
Item 6 (Plan B): Grasp-quality predictor (scripts/train_grasp_predictor.py).

Trains a network on first-frame student obs (+ gravity_in_palm_frame) to predict
P(strict_success) for each of K=64 configs using >= 3 fresh-draw labels, then
runs the argmax config as an open-loop ramp and evaluates 100 train episodes.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2
from scripts.oracle_search import build_candidate_configs


def _collect_labels_worker(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    worker_id, n_episodes, k_configs, reps, base_seed, act_force_limit = job
    configs = build_candidate_configs(k_configs, seed=0)
    rng = np.random.default_rng(base_seed + worker_id * 777)
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        history_len=1,
        use_delta_actions=False,
        max_tilt_deg=135.0,
        pulse_range=(0.5, 2.0),
        act_force_limit=act_force_limit,
    )
    xs, ys = [], []
    for i in range(n_episodes):
        ep_seed = base_seed + worker_id * 10000 + i
        obs0, info = env.reset(seed=ep_seed)
        ep_tilt = float(info["tilt_deg"])
        g_target = env._gravity_in_palm_frame()
        feat = np.concatenate([obs0, g_target]).astype(np.float32)

        probs = np.zeros(k_configs, dtype=np.float32)
        for ci, cfg in enumerate(configs):
            hits = 0
            for _ in range(reps):
                env.reset(seed=ep_seed, options={"tilt_deg": ep_tilt})
                env.resample_disturbances(rng)
                last_info = {}
                for s in range(env.max_episode_steps):
                    alpha = min(1.0, (s + 1) / 25.0)
                    act = (-1.0 + alpha * (cfg + 1.0)).astype(np.float32)
                    _, _, t, tr, last_info = env.step(act)
                    if t or tr:
                        break
                hits += int(bool(last_info.get("success_strict", False)))
            probs[ci] = hits / float(reps)
        xs.append(feat)
        ys.append(probs)
    env.close()
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class GraspQualityNet(nn.Module):
    def __init__(self, in_dim: int, k_configs: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, k_configs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-objects", type=int, default=400)
    parser.add_argument("--k-configs", type=int, default=64)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--act-force-limit", type=float, default=0.40)
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "plan_b_predictor.json"))
    args = parser.parse_args()

    per_w = max(1, (args.n_objects + args.workers - 1) // args.workers)
    jobs = [(w, per_w, args.k_configs, args.reps, 80000, args.act_force_limit) for w in range(args.workers)]
    t0 = time.perf_counter()
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            parts = pool.map(_collect_labels_worker, jobs)
    else:
        parts = [_collect_labels_worker(jobs[0])]

    x = np.concatenate([p[0] for p in parts], axis=0)
    y = np.concatenate([p[1] for p in parts], axis=0)
    x_mean, x_std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-4)
    xn = ((x - x_mean) / x_std).astype(np.float32)

    net = GraspQualityNet(x.shape[1], args.k_configs)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(xn), torch.from_numpy(y)), batch_size=64, shuffle=True)
    for _ in range(args.epochs):
        net.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(net(bx), by)
            loss.backward()
            opt.step()

    net.eval()
    configs = build_candidate_configs(args.k_configs, seed=0)
    env = RoboticHandEnvV2(
        object_type="random", grasp_mode="power", split="train",
        procedural=True, domain_rand=True, force_sensor=True,
        history_len=1, use_delta_actions=False,
        max_tilt_deg=135.0, pulse_range=(0.5, 2.0), act_force_limit=args.act_force_limit,
    )
    n_succ, n_brk, n_drp, n_unh = 0, 0, 0, 0
    with torch.no_grad():
        for i in range(args.eval_episodes):
            obs0, info = env.reset(seed=50000 + i)
            feat = np.concatenate([obs0, env._gravity_in_palm_frame()]).astype(np.float32)
            fn = ((feat - x_mean) / x_std).astype(np.float32)
            ci = int(torch.argmax(net(torch.from_numpy(fn).unsqueeze(0))).item())
            cfg = configs[ci]
            last_info = info
            for s in range(env.max_episode_steps):
                alpha = min(1.0, (s + 1) / 25.0)
                act = (-1.0 + alpha * (cfg + 1.0)).astype(np.float32)
                _, _, t, tr, last_info = env.step(act)
                if t or tr:
                    break
            if last_info.get("broken", False):
                n_brk += 1
            elif last_info.get("ever_dropped", False) or last_info.get("dropped", False):
                n_drp += 1
            elif last_info.get("success_strict", False):
                n_succ += 1
            else:
                n_unh += 1
    env.close()

    res = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_objects": len(x),
        "episodes": args.eval_episodes,
        "act_force_limit": args.act_force_limit,
        "success_strict": round(n_succ / args.eval_episodes, 4),
        "broken": round(n_brk / args.eval_episodes, 4),
        "dropped": round(n_drp / args.eval_episodes, 4),
        "unheld": round(n_unh / args.eval_episodes, 4),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
