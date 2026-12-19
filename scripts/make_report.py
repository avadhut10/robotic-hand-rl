"""
P0.4 Reporting tool (scripts/make_report.py).

Evaluates checkpoints (3+ seeds) on train and all graded OOD splits
(ood_size, ood_mass, ood_shape, ood_friction, ood_fragile), 100 episodes each,
fixed seeds, reporting mean +- 95% CI with paired columns:
success, broken, dropped, mean_hold_force, force_margin.
Also summarizes final checkpoint and mean of last 3 evals (no peak curve).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2
from scripts.train_step2_rl import SquashedGaussianActor

SPLITS = ("train", "ood_size", "ood_mass", "ood_shape", "ood_friction", "ood_fragile")


@torch.no_grad()
def eval_ckpt_on_split(
    ckpt_path: Path,
    split: str,
    n_episodes: int = 100,
    max_tilt_deg: float = 135.0,
    pulse_max: float = 2.0,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = SquashedGaussianActor(obs_dim=int(ckpt["obs_dim"]), act_dim=6, hidden=256)
    if "log_std" in ckpt["state_dict"]:
        actor.load_state_dict(ckpt["state_dict"])
    else:
        actor.load_bc_weights(ckpt["state_dict"])
    actor.eval()
    obs_mean = ckpt["obs_mean"].astype(np.float32)
    obs_std = ckpt["obs_std"].astype(np.float32)

    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split=split,
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        history_len=4,
        max_tilt_deg=max_tilt_deg,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
    )

    succ, broken, dropped, hold_f, margin = [], [], [], [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=50000 + i)
        ep_s, ep_b, ep_d = False, False, False
        last_info = info
        for _ in range(env.max_episode_steps):
            x = ((obs - obs_mean) / obs_std).astype(np.float32)
            act, _ = actor.sample(torch.from_numpy(x).unsqueeze(0), deterministic=True)
            obs, _, term, trunc, info = env.step(act.squeeze(0).numpy())
            ep_s = ep_s or bool(info["is_success"])
            ep_b = ep_b or bool(info["broken"])
            ep_d = ep_d or bool(info["dropped"])
            last_info = info
            if term or trunc:
                break
        succ.append(float(ep_s))
        broken.append(float(ep_b))
        dropped.append(float(ep_d))
        hold_f.append(float(last_info.get("mean_hold_force", 0.0)))
        margin.append(float(last_info.get("force_margin", 0.0)))

    env.close()
    return {
        "split": split,
        "episodes": n_episodes,
        "success": float(np.mean(succ)),
        "broken": float(np.mean(broken)),
        "dropped": float(np.mean(dropped)),
        "mean_hold_force": float(np.mean(hold_f)),
        "force_margin": float(np.mean(margin)),
    }


def ci95(vals: list[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    return float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)))


def summarize_last3(metrics_paths: list[Path]) -> dict:
    last3_means = []
    for mp in metrics_paths:
        m = json.loads(mp.read_text(encoding="utf-8"))
        curve = m.get("curve", [])
        if curve:
            tail = [pt["success_rate"] for pt in curve[-3:]]
            last3_means.append(float(np.mean(tail)))
    if not last3_means:
        return {"mean_last3": None, "ci95_last3": None}
    return {
        "mean_last3": round(float(np.mean(last3_means)), 4),
        "ci95_last3": round(ci95(last3_means), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default=str(PROJECT_DIR / "runs" / "step2_rl"))
    parser.add_argument("--methods", nargs="+", default=["D0_sac_scratch", "D2_bc_init_sac", "D3_rlpd", "D4_residual"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "report_v2.json"))
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    report = {}
    for method in args.methods:
        ckpts = [run_dir / f"{method}_s{s}" / "actor.pt" for s in args.seeds]
        ckpts = [c for c in ckpts if c.exists()]
        if not ckpts:
            continue
        mpaths = [c.parent / "metrics.json" for c in ckpts if (c.parent / "metrics.json").exists()]
        method_res = {"n_seeds": len(ckpts), "last3_eval": summarize_last3(mpaths), "splits": {}}
        for sp in SPLITS:
            seed_rows = [eval_ckpt_on_split(c, sp, n_episodes=args.episodes) for c in ckpts]
            agg = {}
            for k in ("success", "broken", "dropped", "mean_hold_force", "force_margin"):
                vals = [r[k] for r in seed_rows]
                agg[k] = {"mean": round(float(np.mean(vals)), 4), "ci95": round(ci95(vals), 4)}
            method_res["splits"][sp] = agg
            print(
                f"{method:15s} | {sp:12s} | succ={agg['success']['mean']*100:5.1f}+-{agg['success']['ci95']*100:4.1f}% "
                f"| brk={agg['broken']['mean']*100:5.1f}% | drp={agg['dropped']['mean']*100:5.1f}% "
                f"| holdF={agg['mean_hold_force']['mean']:.2f}N | margin={agg['force_margin']['mean']:.2f}N"
            )
        report[method] = method_res

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
