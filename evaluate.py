"""
Phase 4 Evaluation Script:
  - Evaluates a run directory (loads best_model.zip + matching best_vecnormalize.pkl)
  - Fixed eval seeds (1000..1000+N-1)
  - Saves results/summary.csv, learning curve, and close-camera GIF with contact points
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import mujoco
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.robotic_hand_env_v2 import GRASP_MODES, RoboticHandEnvV2


def load_policy(model_path: Path, env: VecNormalize):
    for cls in (SAC, TD3, PPO):
        try:
            return cls.load(str(model_path), env=env)
        except Exception:
            continue
    raise RuntimeError(f"Could not load model {model_path}")


def render_close_frame(env: RoboticHandEnvV2, renderer: mujoco.Renderer) -> np.ndarray:
    palm_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "palm_center")
    cam = mujoco.MjvCamera()
    cam.lookat[:] = env.data.site_xpos[palm_id]
    cam.distance = 0.25
    cam.azimuth = 135.0
    cam.elevation = -25.0

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    renderer.update_scene(env.data, camera=cam, scene_option=opt)
    return renderer.render()


def plot_learning_curve(eval_npz: Path, out_png: Path) -> None:
    if not eval_npz.exists():
        return
    data = np.load(eval_npz)
    timesteps = data["timesteps"]
    results = data["results"]
    mean_rew = results.mean(axis=1)
    std_rew = results.std(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
    ax.plot(timesteps, mean_rew, marker="o", linewidth=2, label="Mean Eval Return")
    ax.fill_between(timesteps, mean_rew - std_rew, mean_rew + std_rew, alpha=0.2)
    ax.set_title("RoboticHandEnvV2 Eval Learning Curve")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RoboticHandEnvV2 run")
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to runs/<timestamp>_<algo>_s<seed>")
    parser.add_argument("--grasp-mode", choices=["all", *GRASP_MODES], default="power")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-tilt-deg", type=float, default=0.0)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    model_path = args.run_dir / "best_model.zip"
    vn_path = args.run_dir / "best_vecnormalize.pkl"
    if not model_path.exists():
        model_path = args.run_dir / "final_model.zip"
    if not vn_path.exists():
        vn_path = args.run_dir / "final_vecnormalize.pkl"

    results_dir = PROJECT_DIR / "results"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(args.run_dir / "evaluations.npz", figures_dir / f"{args.run_dir.name}_curve.png")

    modes = GRASP_MODES if args.grasp_mode == "all" else (args.grasp_mode,)
    rows = []

    for mode in modes:
        base_env = DummyVecEnv(
            [lambda m=mode: RoboticHandEnvV2(grasp_mode=m, max_tilt_deg=args.max_tilt_deg)]
        )
        env = VecNormalize.load(str(vn_path), base_env) if vn_path.exists() else base_env
        if isinstance(env, VecNormalize):
            env.training = False
            env.norm_reward = False
        model = load_policy(model_path, env)
        raw_env: RoboticHandEnvV2 = env.envs[0].unwrapped
        renderer = None if args.no_gif else mujoco.Renderer(raw_env.model, height=480, width=640)

        ep_returns, ep_success, ep_hold, ep_drop, ep_digits, ep_forces = [], [], [], [], [], []
        gif_frames = []

        for ep in range(args.episodes):
            raw_env.reset(seed=1000 + ep)
            obs = env.reset()
            done = False
            ret = 0.0
            any_ok = False
            dropped = False
            last_info = {}
            prev_act = np.zeros(6)
            smooth_vals = []

            while not done:
                act, _ = model.predict(obs, deterministic=True)
                smooth_vals.append(float(np.linalg.norm(act[0] - prev_act)))
                prev_act = act[0].copy()
                obs, r, dones, infos = env.step(act)
                ret += float(r[0])
                done = bool(dones[0])
                last_info = infos[0]
                any_ok = any_ok or bool(last_info.get("is_success", False))
                dropped = dropped or bool(last_info.get("dropped", False))
                if ep == 0 and renderer is not None:
                    gif_frames.append(render_close_frame(raw_env, renderer))

            ep_returns.append(ret)
            ep_success.append(float(any_ok))
            ep_hold.append(float(last_info.get("max_hold", 0)))
            ep_drop.append(float(dropped))
            ep_digits.append(float(last_info.get("n_digits", 0)))
            ep_forces.append(float(last_info.get("total_normal_force", 0.0)))

        if renderer is not None:
            renderer.close()
        if gif_frames:
            gif_path = results_dir / f"{args.run_dir.name}_{mode}.gif"
            imageio.mimsave(gif_path, gif_frames, fps=20)
            print(f"Saved close-camera GIF -> {gif_path}")
        env.close()

        row = {
            "run": args.run_dir.name,
            "mode": mode,
            "episodes": args.episodes,
            "success_rate": round(float(np.mean(ep_success)), 4),
            "mean_return": round(float(np.mean(ep_returns)), 2),
            "mean_max_hold": round(float(np.mean(ep_hold)), 2),
            "drop_rate": round(float(np.mean(ep_drop)), 4),
            "mean_n_digits": round(float(np.mean(ep_digits)), 2),
            "mean_normal_force_N": round(float(np.mean(ep_forces)), 3),
        }
        rows.append(row)
        print(row)

    csv_path = results_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary -> {csv_path}")


if __name__ == "__main__":
    main()
