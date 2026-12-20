"""
Task C: BC student on search-based oracle demos (scripts/bc_oracle_train.py).

Trains 256x256 LayerNorm MLP on obs_student only from data/demos_oracle/,
evaluates 100 train episodes under stable_grasp, and prints:
  oracle, best_single_constant, constant_close, and BC student side by side.
Gate C: student >= best_constant + 10 pts, >= 65% overall, broken <= 5%.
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


@torch.no_grad()
def eval_student_100(
    actor: BCActor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    n_episodes: int = 100,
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
    )
    actor.eval()
    st, pw, brk, drp, hf = [], [], [], [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=50000 + i)
        ep_st, ep_pw, ep_b, ep_d = False, False, False, False
        last_info = info
        for _ in range(env.max_episode_steps):
            x = ((obs - obs_mean) / obs_std).astype(np.float32)
            act = actor(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
            obs, _, t, tr, info = env.step(act)
            ep_st = ep_st or bool(info["stable_grasp"])
            ep_pw = ep_pw or bool(info["power_grasp"])
            ep_b = ep_b or bool(info["broken"])
            ep_d = ep_d or bool(info["dropped"])
            last_info = info
            if t or tr:
                break
        st.append(float(ep_st))
        pw.append(float(ep_pw))
        brk.append(float(ep_b))
        drp.append(float(ep_d))
        hf.append(float(last_info.get("mean_hold_force", 0.0)))
    env.close()
    return {
        "episodes": n_episodes,
        "stable_grasp": round(float(np.mean(st)), 4),
        "power_grasp": round(float(np.mean(pw)), 4),
        "broken": round(float(np.mean(brk)), 4),
        "dropped": round(float(np.mean(drp)), 4),
        "mean_hold_force_N": round(float(np.mean(hf)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-dir", type=str, default=str(PROJECT_DIR / "data" / "demos_oracle"))
    parser.add_argument("--oracle-json", type=str, default=str(PROJECT_DIR / "results" / "oracle_search.json"))
    parser.add_argument("--out-ckpt", type=str, default=str(PROJECT_DIR / "models" / "bc_oracle" / "bc_student.pt"))
    parser.add_argument("--out-json", type=str, default=str(PROJECT_DIR / "results" / "bc_oracle_results.json"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_tr, y_tr, x_va, y_va = load_demo_shards(Path(args.demo_dir))
    obs_mean = x_tr.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(x_tr.std(axis=0), 1e-4).astype(np.float32)

    actor = BCActor(obs_dim=x_tr.shape[1], act_dim=y_tr.shape[1], hidden=256)
    opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    xn_tr = ((x_tr - obs_mean) / obs_std).astype(np.float32)
    xn_va = ((x_va - obs_mean) / obs_std).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(xn_tr), torch.from_numpy(y_tr.astype(np.float32))), batch_size=512, shuffle=True)

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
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
        if ep % 5 == 0 or ep == args.epochs:
            print(f"epoch {ep:2d}/{args.epochs} | tr_mse={tot/len(loader):.5f} | val_mse={val_mse:.5f}", flush=True)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": actor.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "obs_dim": x_tr.shape[1]}, out_ckpt)

    stu_res = eval_student_100(actor, obs_mean, obs_std, n_episodes=args.eval_episodes)

    oracle_data = json.loads(Path(args.oracle_json).read_text(encoding="utf-8")) if Path(args.oracle_json).exists() else {}
    oracle_succ = float(oracle_data.get("oracle_overall", 0.0))
    best_const_succ = float(oracle_data.get("best_single_cfg_succ", 0.0))

    gate_c = (
        stu_res["stable_grasp"] >= best_const_succ + 0.10
        and stu_res["stable_grasp"] >= 0.65
        and stu_res["broken"] <= 0.05
    )

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "oracle_overall": oracle_succ,
        "best_single_constant": best_const_succ,
        "constant_close_train_stable_grasp": 0.56,
        "bc_student": stu_res,
        "gate_c_passed": gate_c,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Side-by-Side (train, stable_grasp) ===")
    print(f"  Oracle (search)     : {oracle_succ*100:5.1f}%")
    print(f"  Best single constant: {best_const_succ*100:5.1f}%")
    print(f"  constant_close      :  56.0%")
    print(f"  BC student          : {stu_res['stable_grasp']*100:5.1f}% (broken={stu_res['broken']*100:.1f}%, dropped={stu_res['dropped']*100:.1f}%, holdF={stu_res['mean_hold_force_N']:.2f}N)")
    print(f"Gate C passed: {gate_c}")


if __name__ == "__main__":
    main()
