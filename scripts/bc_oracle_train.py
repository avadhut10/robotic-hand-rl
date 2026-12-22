"""
Item 5 & 7: BC + DAgger student on robust search demos (scripts/bc_oracle_train.py).

- Trains 256x256 LayerNorm MLP on obs_student only from data/demos_oracle_strict/.
- DAgger relabeling: rolls out student on dataset episodes and relabels with
  clip((q_des - env._target_ctrl) / 0.06, -1, 1) for that episode's fixed win_cfg.
- Evaluates 100 train episodes under info["success_strict"] with mutually
  exclusive success/broken/dropped/unheld summing to 100%.
- Gate C: >= 65% AND >= best_constant(strict) + 10 pts AND broken <= 5%.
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

from bc_train import BCActor, load_demo_shards
from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def load_episode_metas(demo_dir: Path) -> list[dict]:
    metas = []
    for sp in sorted(demo_dir.glob("shard_*.npz")):
        d = np.load(sp, allow_pickle=False)
        metas.extend(json.loads(str(d["meta_json"])))
    return metas


@torch.no_grad()
def collect_dagger_fixed_cfg(
    actor: BCActor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    metas: list[dict],
    n_episodes: int = 200,
    act_force_limit: float = 0.40,
    ramp_steps: int = 25,
    rng_seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    chosen = rng.choice(len(metas), size=min(n_episodes, len(metas)), replace=False)

    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        history_len=4,
        use_delta_actions=True,
        max_tilt_deg=135.0,
        pulse_range=(0.5, 2.0),
        act_force_limit=act_force_limit,
    )
    actor.eval()
    obs_list, act_list = [], []
    for idx in chosen:
        m = metas[int(idx)]
        win_cfg = np.asarray(m["win_cfg"], dtype=np.float32)
        q_target_rad = env._ctrl_low + 0.5 * (win_cfg + 1.0) * (env._ctrl_high - env._ctrl_low)

        obs, _ = env.reset(seed=int(m["seed"]), options={"tilt_deg": float(m["tilt_deg"])})
        for s in range(env.max_episode_steps):
            alpha = min(1.0, (s + 1) / float(ramp_steps))
            q_des = env._ctrl_low + alpha * (q_target_rad - env._ctrl_low)
            teacher_act = np.clip((q_des - env._target_ctrl) / 0.06, -1.0, 1.0).astype(np.float32)

            obs_list.append(obs.astype(np.float32))
            act_list.append(teacher_act)

            x = ((obs - obs_mean) / obs_std).astype(np.float32)
            stu_act = actor(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
            obs, _, t, tr, _ = env.step(stu_act)
            if t or tr:
                break
    env.close()
    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


@torch.no_grad()
def eval_student_strict(
    actor: BCActor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    n_episodes: int = 100,
    act_force_limit: float = 0.40,
) -> dict:
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        history_len=4,
        use_delta_actions=True,
        max_tilt_deg=135.0,
        pulse_range=(0.5, 2.0),
        act_force_limit=act_force_limit,
    )
    actor.eval()
    n_succ, n_brk, n_drp, n_unh = 0, 0, 0, 0
    stable_f = []
    for i in range(n_episodes):
        obs, info = env.reset(seed=50000 + i)
        last_info = info
        for _ in range(env.max_episode_steps):
            x = ((obs - obs_mean) / obs_std).astype(np.float32)
            act = actor(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
            obs, _, t, tr, info = env.step(act)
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
        "episodes": n_episodes,
        "act_force_limit": act_force_limit,
        "success_strict": round(n_succ / n_episodes, 4),
        "broken": round(n_brk / n_episodes, 4),
        "dropped": round(n_drp / n_episodes, 4),
        "unheld": round(n_unh / n_episodes, 4),
        "mean_stable_force_N": round(float(np.mean(stable_f)), 3),
    }


def _train_loop(
    actor: BCActor,
    opt: torch.optim.Optimizer,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    epochs: int,
) -> None:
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
            print(f"  epoch {ep:2d}/{epochs} | tr_mse={tot/len(loader):.5f} | val_mse={val_mse:.5f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-dir", type=str, default=str(PROJECT_DIR / "data" / "demos_oracle_strict"))
    parser.add_argument("--oracle-json", type=str, default=str(PROJECT_DIR / "results" / "oracle_search.json"))
    parser.add_argument("--baselines-json", type=str, default=str(PROJECT_DIR / "results" / "baselines_strict.json"))
    parser.add_argument("--out-ckpt", type=str, default=str(PROJECT_DIR / "models" / "bc_oracle_strict" / "bc_student.pt"))
    parser.add_argument("--out-json", type=str, default=str(PROJECT_DIR / "results" / "bc_oracle_strict_results.json"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dagger-rounds", type=int, default=3)
    parser.add_argument("--dagger-episodes", type=int, default=200)
    parser.add_argument("--dagger-epochs", type=int, default=6)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--act-force-limit", type=float, default=0.40)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_ckpt = Path(args.out_ckpt)
    if args.eval_only:
        ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        actor = BCActor(obs_dim=int(ckpt["obs_dim"]), act_dim=6, hidden=256)
        actor.load_state_dict(ckpt["state_dict"])
        res = eval_student_strict(actor, ckpt["obs_mean"], ckpt["obs_std"], args.eval_episodes, args.act_force_limit)
        print(json.dumps(res, indent=2))
        return

    x_tr, y_tr, x_va, y_va = load_demo_shards(Path(args.demo_dir))
    metas = load_episode_metas(Path(args.demo_dir))
    obs_mean = x_tr.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(x_tr.std(axis=0), 1e-4).astype(np.float32)

    actor = BCActor(obs_dim=x_tr.shape[1], act_dim=y_tr.shape[1], hidden=256)
    opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-5)

    t0 = time.perf_counter()
    print("=== Initial BC ===")
    _train_loop(actor, opt, x_tr, y_tr, x_va, y_va, obs_mean, obs_std, args.epochs)

    for r in range(1, args.dagger_rounds + 1):
        nx, ny = collect_dagger_fixed_cfg(actor, obs_mean, obs_std, metas, n_episodes=args.dagger_episodes, act_force_limit=args.act_force_limit, rng_seed=1000 + r)
        x_tr = np.concatenate([x_tr, nx], axis=0)
        y_tr = np.concatenate([y_tr, ny], axis=0)
        print(f"=== DAgger round {r}/{args.dagger_rounds} (n={len(x_tr)}) ===")
        _train_loop(actor, opt, x_tr, y_tr, x_va, y_va, obs_mean, obs_std, args.dagger_epochs)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": actor.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "obs_dim": x_tr.shape[1]}, out_ckpt)

    stu_res = eval_student_strict(actor, obs_mean, obs_std, args.eval_episodes, args.act_force_limit)

    oracle_succ = 0.0
    if Path(args.oracle_json).exists():
        oracle_succ = float(json.loads(Path(args.oracle_json).read_text(encoding="utf-8")).get("oracle_overall", 0.0))

    best_const_strict, const_close_strict = 0.0, 0.0
    if Path(args.baselines_json).exists():
        rows = json.loads(Path(args.baselines_json).read_text(encoding="utf-8")).get("rows", [])
        for row in rows:
            if row["split"] == "train" and row["policy"] == "best_single_constant":
                best_const_strict = float(row["success_strict"])
            if row["split"] == "train" and row["policy"] == "constant_close":
                const_close_strict = float(row["success_strict"])

    gate_c = (
        stu_res["success_strict"] >= 0.65
        and stu_res["success_strict"] >= best_const_strict + 0.10
        and stu_res["broken"] <= 0.05
    )

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "oracle_strict": oracle_succ,
        "best_single_constant_strict": best_const_strict,
        "constant_close_strict": const_close_strict,
        "bc_dagger_student": stu_res,
        "gate_c_passed": gate_c,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Side-by-Side (train, success_strict) ===")
    print(f"  Oracle (search)       : {oracle_succ*100:5.1f}%")
    print(f"  Best single constant  : {best_const_strict*100:5.1f}%")
    print(f"  constant_close        : {const_close_strict*100:5.1f}%")
    print(f"  BC+DAgger student     : {stu_res['success_strict']*100:5.1f}% (brk={stu_res['broken']*100:.1f}%, drp={stu_res['dropped']*100:.1f}%, unh={stu_res['unheld']*100:.1f}%, stableF={stu_res['mean_stable_force_N']:.2f}N)")
    print(f"Gate C passed: {gate_c}")


if __name__ == "__main__":
    main()
