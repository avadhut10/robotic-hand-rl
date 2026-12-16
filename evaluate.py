"""
Evaluate a trained RL policy across all 4 grasping techniques (power, tripod, pinch, lateral)
on the circular object, plot learning curves, and save a demo GIF.

Usage:
    python evaluate.py
    python evaluate.py --episodes 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.robotic_hand_env import GRASP_TECHNIQUES, RoboticHandEnv


def load_policy(model_path: Path, env: VecNormalize):
    try:
        return SAC.load(str(model_path), env=env)
    except Exception:
        return PPO.load(str(model_path), env=env)


def plot_learning_curve(eval_npz: Path, out_png: Path) -> None:
    if not eval_npz.exists():
        print(f"[SKIP] No evaluations.npz found at {eval_npz}")
        return
    data = np.load(eval_npz)
    timesteps = data["timesteps"]
    results = data["results"]
    mean_rew = results.mean(axis=1)
    std_rew = results.std(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ax.plot(timesteps, mean_rew, marker="o", linewidth=2, label="Mean Eval Reward")
    ax.fill_between(timesteps, mean_rew - std_rew, mean_rew + std_rew, alpha=0.2)
    ax.set_title("Robotic Hand RL Training Progress (Multi-Grasp)")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved learning curve -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RoboticHandEnv across grasp techniques")
    parser.add_argument("--model", type=Path, default=PROJECT_DIR / "models" / "best_model.zip")
    default_vn = PROJECT_DIR / "models" / "best_vec_normalize.pkl"
    if not default_vn.exists():
        default_vn = PROJECT_DIR / "models" / "vec_normalize.pkl"
    parser.add_argument("--vecnorm", type=Path, default=default_vn)
    parser.add_argument("--grasp-mode", choices=["all", *GRASP_TECHNIQUES], default="power")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per grasp technique")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(PROJECT_DIR / "logs" / "evaluations.npz", results_dir / "learning_curve.png")

    render_mode = None if args.no_gif else "rgb_array"
    per_technique_metrics: dict[str, dict] = {}
    gif_frames: list[np.ndarray] = []

    modes = GRASP_TECHNIQUES if args.grasp_mode == "all" else (args.grasp_mode,)
    for mode in modes:
        base_env = DummyVecEnv([lambda m=mode: RoboticHandEnv(render_mode=render_mode, object_type="sphere", grasp_mode=m)])
        if args.vecnorm.exists():
            env = VecNormalize.load(str(args.vecnorm), base_env)
            env.training = False
            env.norm_reward = False
        else:
            env = base_env

        model = load_policy(args.model, env)
        ep_rewards, ep_lengths, ep_successes, ep_sustained = [], [], [], []

        for ep in range(args.episodes):
            obs = env.reset()
            done = False
            total_r = 0.0
            steps = 0
            any_success = False
            final_success = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, infos = env.step(action)
                total_r += float(reward[0])
                steps += 1
                done = bool(dones[0])
                step_ok = bool(infos[0].get("is_success", False))
                if step_ok:
                    any_success = True
                if done:
                    final_success = step_ok
                if ep == 0 and not args.no_gif and steps % 4 == 0:
                    frame = env.envs[0].render()
                    if frame is not None:
                        gif_frames.append(frame)

            ep_rewards.append(total_r)
            ep_lengths.append(steps)
            ep_successes.append(any_success)
            ep_sustained.append(final_success)

        env.close()
        per_technique_metrics[mode] = {
            "mean_return": round(float(np.mean(ep_rewards)), 2),
            "mean_length": round(float(np.mean(ep_lengths)), 1),
            "grasp_success_rate": round(float(np.mean(ep_successes)), 3),
            "sustained_hold_rate": round(float(np.mean(ep_sustained)), 3),
        }
        print(f"[{mode:8s}] {per_technique_metrics[mode]}")

    if gif_frames:
        gif_path = results_dir / "policy_demo.gif"
        imageio.mimsave(gif_path, gif_frames, fps=20)
        print(f"Saved multi-grasp demo GIF -> {gif_path} ({len(gif_frames)} frames)")

    metrics_path = results_dir / "eval_metrics.json"
    metrics_path.write_text(json.dumps(per_technique_metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
