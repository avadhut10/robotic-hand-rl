"""
Phase C3/C4: Behaviour Cloning + DAgger training (bc_train.py).

Trains a 256x256 LayerNorm MLP policy on student observations from demo shards,
evaluates offline MSE and online TRAIN / HELD-OUT rollout success, then runs
DAgger rounds relabeling student-visited states with the privileged ReactiveGraspController.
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

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from controllers.reactive_grasp import ReactiveGraspController
from envs.robotic_hand_env_v2 import RoboticHandEnvV2


class BCActor(nn.Module):
    """256x256 LayerNorm MLP with tanh action head."""

    def __init__(self, obs_dim: int, act_dim: int = 6, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_demo_shards(demo_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load shards and split 90/10 by episode boundaries (no transition leakage)."""
    shards = sorted(demo_dir.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz found in {demo_dir}")

    train_obs, train_act = [], []
    val_obs, val_act = [], []
    for sp in shards:
        d = np.load(sp, allow_pickle=False)
        obs = d["obs_student"]
        act = d["action"]
        lengths = d["ep_lengths"]
        n_eps = len(lengths)
        n_val = max(1, int(0.10 * n_eps))
        split_step = int(np.sum(lengths[: n_eps - n_val]))
        train_obs.append(obs[:split_step])
        train_act.append(act[:split_step])
        val_obs.append(obs[split_step:])
        val_act.append(act[split_step:])

    return (
        np.concatenate(train_obs, axis=0),
        np.concatenate(train_act, axis=0),
        np.concatenate(val_obs, axis=0),
        np.concatenate(val_act, axis=0),
    )


@torch.no_grad()
def eval_policy_online(
    actor: BCActor | None,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    split: str,
    n_episodes: int = 30,
    blind: bool = False,
    max_tilt_deg: float = 135.0,
    pulse_max: float = 2.0,
    use_demonstrator: bool = False,
) -> dict:
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split=split,
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        blind=blind,
        history_len=4,
        max_tilt_deg=max_tilt_deg,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
    )
    ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=True) if use_demonstrator else None
    if actor is not None:
        actor.eval()

    succ, broken, dropped, peak_f, hold_f = [], [], [], [], []
    base_seed = 40000 if split == "held_out" else 30000
    for i in range(n_episodes):
        obs, info = env.reset(seed=base_seed + i)
        if ctrl is not None:
            ctrl.reset()
        ep_s, ep_b, ep_d = False, False, False
        last_info = info
        for _ in range(env.max_episode_steps):
            if ctrl is not None:
                act = ctrl.act(info["obs_teacher"], grasp_mode=info["grasp_mode"])
            else:
                x = (obs - obs_mean) / obs_std
                act = actor(torch.from_numpy(x).float().unsqueeze(0)).squeeze(0).numpy()
            obs, _, term, trunc, info = env.step(act)
            ep_s = ep_s or bool(info["is_success"])
            ep_b = ep_b or bool(info["broken"])
            ep_d = ep_d or bool(info["dropped"])
            last_info = info
            if term or trunc:
                break
        succ.append(float(ep_s))
        broken.append(float(ep_b))
        dropped.append(float(ep_d))
        peak_f.append(float(last_info.get("peak_force", 0.0)))
        hold_f.append(float(last_info.get("mean_hold_force", 0.0)))

    env.close()
    return {
        "split": split,
        "episodes": n_episodes,
        "success_rate": round(float(np.mean(succ)), 4),
        "broken_rate": round(float(np.mean(broken)), 4),
        "drop_rate": round(float(np.mean(dropped)), 4),
        "mean_peak_force_N": round(float(np.mean(peak_f)), 3),
        "mean_hold_force_N": round(float(np.mean(hold_f)), 3),
    }


def train_epochs(
    actor: BCActor,
    opt: torch.optim.Optimizer,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    epochs: int,
    batch_size: int = 512,
    eval_every: int = 5,
    blind: bool = False,
) -> list[dict]:
    xn_tr = ((x_train - obs_mean) / obs_std).astype(np.float32)
    xn_va = ((x_val - obs_mean) / obs_std).astype(np.float32)
    ds = TensorDataset(torch.from_numpy(xn_tr), torch.from_numpy(y_train.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    loss_fn = nn.MSELoss()

    history = []
    for ep in range(1, epochs + 1):
        actor.train()
        tot_loss, n_batches = 0.0, 0
        for bx, by in loader:
            opt.zero_grad()
            pred = actor(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1

        actor.eval()
        with torch.no_grad():
            val_pred = actor(torch.from_numpy(xn_va))
            val_mse = float(loss_fn(val_pred, torch.from_numpy(y_val.astype(np.float32))).item())

        row = {"epoch": ep, "train_mse": round(tot_loss / max(1, n_batches), 5), "val_mse": round(val_mse, 5)}
        if ep % eval_every == 0 or ep == epochs:
            tr_eval = eval_policy_online(actor, obs_mean, obs_std, "train", n_episodes=20, blind=blind)
            ho_eval = eval_policy_online(actor, obs_mean, obs_std, "held_out", n_episodes=20, blind=blind)
            row["train_succ"] = tr_eval["success_rate"]
            row["held_out_succ"] = ho_eval["success_rate"]
            print(f"  epoch {ep:2d} | tr_mse={row['train_mse']:.5f} val_mse={row['val_mse']:.5f} | train_succ={row['train_succ']*100:5.1f}% held_out={row['held_out_succ']*100:5.1f}%")
        else:
            print(f"  epoch {ep:2d} | tr_mse={row['train_mse']:.5f} val_mse={row['val_mse']:.5f}")
        history.append(row)
    return history


@torch.no_grad()
def collect_dagger_rollouts(
    actor: BCActor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    n_episodes: int = 120,
    seed_offset: int = 60000,
    blind: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        blind=blind,
        history_len=4,
        max_tilt_deg=135.0,
        pulse_range=(0.5, 2.0),
    )
    ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=True)
    actor.eval()

    obs_list, act_list = [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed_offset + i)
        ctrl.reset()
        for _ in range(env.max_episode_steps):
            teacher_act = ctrl.act(info["obs_teacher"], grasp_mode=info["grasp_mode"])
            obs_list.append(obs.astype(np.float32))
            act_list.append(teacher_act.astype(np.float32))

            x = (obs - obs_mean) / obs_std
            stu_act = actor(torch.from_numpy(x).float().unsqueeze(0)).squeeze(0).numpy()
            obs, _, term, trunc, info = env.step(stu_act)
            if term or trunc:
                break
    env.close()
    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-dir", type=str, default=str(PROJECT_DIR / "data" / "demos"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "models" / "bc"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--dagger-rounds", type=int, default=3)
    parser.add_argument("--dagger-episodes", type=int, default=120)
    parser.add_argument("--dagger-epochs", type=int, default=6)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    demo_dir = Path(args.demo_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_tr, y_tr, x_va, y_va = load_demo_shards(demo_dir)
    print(f"Loaded demos: train={len(x_tr)} transitions, val={len(x_va)} transitions, obs_dim={x_tr.shape[1]}")

    obs_mean = x_tr.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(x_tr.std(axis=0), 1e-4).astype(np.float32)

    actor = BCActor(obs_dim=x_tr.shape[1], act_dim=y_tr.shape[1], hidden=256)
    opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-5)

    t0 = time.perf_counter()
    print("\n=== Phase C3: Initial BC Training ===")
    bc_hist = train_epochs(actor, opt, x_tr, y_tr, x_va, y_va, obs_mean, obs_std, epochs=args.epochs, eval_every=5)

    torch.save({"state_dict": actor.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "obs_dim": x_tr.shape[1]}, out_dir / "bc_only.pt")
    bc_tr_eval = eval_policy_online(actor, obs_mean, obs_std, "train", n_episodes=args.eval_episodes)
    bc_ho_eval = eval_policy_online(actor, obs_mean, obs_std, "held_out", n_episodes=args.eval_episodes)
    print(f"BC-only final: train={bc_tr_eval['success_rate']*100:.1f}%, held_out={bc_ho_eval['success_rate']*100:.1f}%")

    print("\n=== Phase C4: DAgger Rounds ===")
    dagger_hist = []
    for r in range(1, args.dagger_rounds + 1):
        new_x, new_y = collect_dagger_rollouts(actor, obs_mean, obs_std, n_episodes=args.dagger_episodes, seed_offset=60000 + r * 1000)
        x_tr = np.concatenate([x_tr, new_x], axis=0)
        y_tr = np.concatenate([y_tr, new_y], axis=0)
        print(f"\nDAgger round {r}/{args.dagger_rounds}: aggregated train transitions = {len(x_tr)}")
        h = train_epochs(actor, opt, x_tr, y_tr, x_va, y_va, obs_mean, obs_std, epochs=args.dagger_epochs, eval_every=args.dagger_epochs)
        dagger_hist.append({"round": r, "n_transitions": len(x_tr), "epochs": h})

    torch.save({"state_dict": actor.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "obs_dim": x_tr.shape[1]}, out_dir / "bc_dagger.pt")
    dag_tr_eval = eval_policy_online(actor, obs_mean, obs_std, "train", n_episodes=args.eval_episodes)
    dag_ho_eval = eval_policy_online(actor, obs_mean, obs_std, "held_out", n_episodes=args.eval_episodes)
    demo_ho_eval = eval_policy_online(None, obs_mean, obs_std, "held_out", n_episodes=args.eval_episodes, use_demonstrator=True)

    ratio = dag_ho_eval["success_rate"] / max(demo_ho_eval["success_rate"], 1e-6)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bc_only": {"train": bc_tr_eval, "held_out": bc_ho_eval, "history": bc_hist},
        "bc_dagger": {"train": dag_tr_eval, "held_out": dag_ho_eval, "rounds": dagger_hist},
        "demonstrator_held_out": demo_ho_eval,
        "held_out_ratio_vs_demonstrator": round(ratio, 4),
    }
    res_path = PROJECT_DIR / "results" / "bc_dagger_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBC+DAgger held_out={dag_ho_eval['success_rate']*100:.1f}% vs Demonstrator held_out={demo_ho_eval['success_rate']*100:.1f}% (ratio={ratio:.2f})")
    print(f"Saved -> {res_path}")


if __name__ == "__main__":
    main()
