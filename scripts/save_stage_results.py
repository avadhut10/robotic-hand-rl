"""
Organize a completed training stage into results/stages/<stage_name>/
(config.json, metrics.json, learning_curve.png, demo_close.gif, best_model.zip, best_vecnormalize.pkl)
and optionally commit & push to GitHub (--push).

Usage:
    python scripts/save_stage_results.py --stage stageB_90deg --max-tilt-deg 90 --push
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.robotic_hand_env_v2 import RoboticHandEnvV2
from evaluate import load_policy, plot_learning_curve, render_close_frame


def find_latest_run() -> Path:
    runs_dir = PROJECT_DIR / "runs"
    candidates = [
        p for p in runs_dir.iterdir()
        if p.is_dir() and (p / "best_model.zip").exists()
    ]
    if not candidates:
        raise FileNotFoundError("No completed run with best_model.zip found in runs/")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive and optionally push a stage's results")
    parser.add_argument("--stage", required=True, help="Folder name under results/stages/, e.g. stageB_90deg")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--grasp-mode", default="power")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-tilt-deg", type=float, default=0.0)
    parser.add_argument("--push", action="store_true", help="Git add, commit, and push results/stages/<stage>")
    args = parser.parse_args()

    run_dir = args.run_dir or find_latest_run()
    out_dir = PROJECT_DIR / "results" / "stages" / args.stage
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy lightweight artifacts (config + best model + best vecnorm)
    for fname in ("config.json", "best_model.zip", "best_vecnormalize.pkl"):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    plot_learning_curve(run_dir / "evaluations.npz", out_dir / "learning_curve.png")

    # Evaluate and render close-camera GIF
    model_path = out_dir / "best_model.zip"
    vn_path = out_dir / "best_vecnormalize.pkl"
    base_env = DummyVecEnv(
        [lambda: RoboticHandEnvV2(grasp_mode=args.grasp_mode, max_tilt_deg=args.max_tilt_deg)]
    )
    env = VecNormalize.load(str(vn_path), base_env) if vn_path.exists() else base_env
    if isinstance(env, VecNormalize):
        env.training = False
        env.norm_reward = False
    model = load_policy(model_path, env)
    raw_env: RoboticHandEnvV2 = env.envs[0].unwrapped
    renderer = mujoco.Renderer(raw_env.model, height=480, width=640)

    ep_returns, ep_success, ep_hold, ep_drop, ep_digits, ep_forces = [], [], [], [], [], []
    gif_frames = []

    for ep in range(args.episodes):
        raw_env.reset(seed=1000 + ep)
        obs = env.reset()
        done = False
        ret, any_ok, dropped, last_info = 0.0, False, False, {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, dones, infos = env.step(act)
            ret += float(r[0])
            done = bool(dones[0])
            last_info = infos[0]
            any_ok = any_ok or bool(last_info.get("is_success", False))
            dropped = dropped or bool(last_info.get("dropped", False))
            if ep == 0:
                gif_frames.append(render_close_frame(raw_env, renderer))
        ep_returns.append(ret)
        ep_success.append(float(any_ok))
        ep_hold.append(float(last_info.get("max_hold", 0)))
        ep_drop.append(float(dropped))
        ep_digits.append(float(last_info.get("n_digits", 0)))
        ep_forces.append(float(last_info.get("total_normal_force", 0.0)))

    renderer.close()
    env.close()

    if gif_frames:
        imageio.mimsave(out_dir / "demo_close.gif", gif_frames, fps=20)

    metrics = {
        "stage": args.stage,
        "source_run": run_dir.name,
        "grasp_mode": args.grasp_mode,
        "max_tilt_deg": args.max_tilt_deg,
        "episodes": args.episodes,
        "success_rate": round(float(np.mean(ep_success)), 4),
        "mean_return": round(float(np.mean(ep_returns)), 2),
        "mean_max_hold": round(float(np.mean(ep_hold)), 2),
        "drop_rate": round(float(np.mean(ep_drop)), 4),
        "mean_n_digits": round(float(np.mean(ep_digits)), 2),
        "mean_normal_force_N": round(float(np.mean(ep_forces)), 3),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Organized stage results -> {out_dir}\n{json.dumps(metrics, indent=2)}")

    if args.push:
        subprocess.run(["git", "-C", str(PROJECT_DIR), "add", str(out_dir)], check=True)
        subprocess.run(
            ["git", "-C", str(PROJECT_DIR), "commit", "-m", f"Add {args.stage} model, metrics, curve, and GIF"],
            check=True,
        )
        subprocess.run(["git", "-C", str(PROJECT_DIR), "push"], check=True)
        print(f"Pushed {args.stage} to GitHub!")


if __name__ == "__main__":
    main()
