"""
Item 1: Information gap check (scripts/bc_info_gap.py).

Trains identical 256x256 LayerNorm BC actors on obs_teacher (privileged: size,
mass, friction, break_force, exact forces) vs obs_student on the same 8k demos,
and evaluates both on 100 train episodes under success_strict.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from bc_train import BCActor
from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def load_paired_shards(demo_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards = sorted(demo_dir.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz in {demo_dir}")
    tr_s, tr_t, tr_a, va_s, va_t, va_a = [], [], [], [], [], []
    for sp in shards:
        d = np.load(sp, allow_pickle=False)
        os_, ot_, act_, lengths = d["obs_student"], d["obs_teacher"], d["action"], d["ep_lengths"]
        n_eps = len(lengths)
        n_val = max(1, int(0.10 * n_eps))
        split_step = int(np.sum(lengths[: n_eps - n_val]))
        tr_s.append(os_[:split_step]); tr_t.append(ot_[:split_step]); tr_a.append(act_[:split_step])
        va_s.append(os_[split_step:]); va_t.append(ot_[split_step:]); va_a.append(act_[split_step:])
    return (
        np.concatenate(tr_s), np.concatenate(tr_t), np.concatenate(tr_a),
        np.concatenate(va_s), np.concatenate(va_t), np.concatenate(va_a),
    )


def train_and_eval(
    label: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    use_teacher: bool,
    epochs: int,
    eval_episodes: int,
) -> dict:
    obs_mean = x_tr.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(x_tr.std(axis=0), 1e-4).astype(np.float32)
    actor = BCActor(obs_dim=x_tr.shape[1], act_dim=y_tr.shape[1], hidden=256)
    opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    xn_tr = ((x_tr - obs_mean) / obs_std).astype(np.float32)
    xn_va = ((x_va - obs_mean) / obs_std).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(xn_tr), torch.from_numpy(y_tr.astype(np.float32))), batch_size=512, shuffle=True)

    for ep in range(1, epochs + 1):
        actor.train()
        tot = 0.0
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(actor(bx), by)
            loss.backward()
            opt.step()
            tot += float(loss.item())
        actor.eval()
        with torch.no_grad():
            val_mse = float(loss_fn(actor(torch.from_numpy(xn_va)), torch.from_numpy(y_va.astype(np.float32))).item())
        if ep % 5 == 0 or ep == epochs:
            print(f"  [{label}] epoch {ep:2d}/{epochs} | tr_mse={tot/len(loader):.5f} | val_mse={val_mse:.5f}", flush=True)

    env = RoboticHandEnvV2(
        object_type="random", grasp_mode="power", split="train",
        procedural=True, domain_rand=True, force_sensor=True,
        history_len=4, use_delta_actions=True,
        max_tilt_deg=135.0, pulse_range=(0.5, 2.0),
    )
    actor.eval()
    n_succ, n_brk, n_drp, n_unh = 0, 0, 0, 0
    stable_f = []
    with torch.no_grad():
        for i in range(eval_episodes):
            obs_s, info = env.reset(seed=50000 + i)
            last_info = info
            for _ in range(env.max_episode_steps):
                obs = info["obs_teacher"] if use_teacher else obs_s
                x = ((obs - obs_mean) / obs_std).astype(np.float32)
                act = actor(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
                obs_s, _, t, tr, info = env.step(act)
                last_info = info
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
            stable_f.append(float(last_info.get("mean_stable_force", 0.0)))
    env.close()

    return {
        "label": label,
        "obs_dim": int(x_tr.shape[1]),
        "final_val_mse": round(val_mse, 5),
        "episodes": eval_episodes,
        "success_strict": round(n_succ / eval_episodes, 4),
        "broken": round(n_brk / eval_episodes, 4),
        "dropped": round(n_drp / eval_episodes, 4),
        "unheld": round(n_unh / eval_episodes, 4),
        "mean_stable_force_N": round(float(np.mean(stable_f)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-dir", type=str, default=str(PROJECT_DIR / "data" / "demos_oracle_strict"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "bc_info_gap.json"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tr_s, tr_t, tr_a, va_s, va_t, va_a = load_paired_shards(Path(args.demo_dir))
    t0 = time.perf_counter()
    res_student = train_and_eval("obs_student", tr_s, tr_a, va_s, va_a, False, args.epochs, args.eval_episodes)
    res_teacher = train_and_eval("obs_teacher", tr_t, tr_a, va_t, va_a, True, args.epochs, args.eval_episodes)

    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "student": res_student, "teacher": res_teacher}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
