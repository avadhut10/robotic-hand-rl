"""
Train and save dedicated specialist RL policies for ALL 4 grasping techniques
(power, tripod, pinch, lateral) on the circular object, then benchmark and
compare all 4 in results/all_grasps_summary.json & all_grasps_comparison.png.

Usage (on 12-core i7-12700 college PC):
    python train_all_grasps.py --n-envs 8 --timesteps 500000 --target-success 0.90
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.robotic_hand_env import GRASP_TECHNIQUES, RoboticHandEnv
from train import SyncVecNormEvalCallback, make_env


def train_one_grasp(
    mode: str,
    algo: str,
    n_envs: int,
    timesteps: int,
    target_success: float,
    patience: int,
    eval_freq: int,
    seed: int,
) -> dict:
    save_dir = PROJECT_DIR / "models" / "grasps" / mode
    logs_dir = PROJECT_DIR / "logs" / "grasps" / mode
    ckpt_dir = save_dir / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env_fns = [make_env(seed + i, mode) for i in range(n_envs)]
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    train_env = vec_cls(env_fns)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    eval_env = DummyVecEnv([make_env(seed + 1000, mode)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    eval_freq_per_env = max(eval_freq // max(n_envs, 1), 1000)
    eval_cb = SyncVecNormEvalCallback(
        eval_env,
        train_env=train_env,
        best_vecnorm_path=save_dir / "best_vec_normalize.pkl",
        target_success=target_success if target_success > 0 else None,
        patience=patience,
        best_model_save_path=str(save_dir),
        log_path=str(logs_dir),
        eval_freq=eval_freq_per_env,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(eval_freq_per_env * 2, 10_000),
        save_path=str(ckpt_dir),
        name_prefix=f"{algo}_{mode}",
        save_vecnormalize=True,
    )

    if algo == "sac":
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            buffer_size=250_000,
            batch_size=256,
            train_freq=1,
            gradient_steps=n_envs,
            tau=0.005,
            gamma=0.99,
            learning_starts=2_000,
            tensorboard_log=str(logs_dir),
            seed=seed,
            verbose=1,
        )
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=128,
            gamma=0.99,
            tensorboard_log=str(logs_dir),
            seed=seed,
            verbose=1,
        )

    print(f"\n{'='*60}\nTraining [{mode.upper()}] | algo={algo.upper()} | n_envs={n_envs} | max_steps={timesteps:,}\n{'='*60}")
    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_cb, ckpt_cb]),
        tb_log_name=f"{algo}_{mode}_n{n_envs}",
        progress_bar=False,
    )

    model.save(str(save_dir / "final_model"))
    train_env.save(str(save_dir / "vec_normalize.pkl"))
    train_env.close()
    eval_env.close()

    # Final deterministic evaluation using best_model + best_vec_normalize
    best_model_path = save_dir / "best_model.zip"
    best_vn_path = save_dir / "best_vec_normalize.pkl"
    if not best_model_path.exists():
        best_model_path = save_dir / "final_model.zip"
    if not best_vn_path.exists():
        best_vn_path = save_dir / "vec_normalize.pkl"

    test_base = DummyVecEnv([lambda m=mode: RoboticHandEnv(object_type="sphere", grasp_mode=m)])
    test_env = VecNormalize.load(str(best_vn_path), test_base)
    test_env.training = False
    test_env.norm_reward = False
    best_model = (SAC if algo == "sac" else PPO).load(str(best_model_path), env=test_env)

    returns, lengths, any_ok, end_ok = [], [], [], []
    for _ in range(10):
        obs = test_env.reset()
        done = False
        ep_r, ep_l, got_ok, final_ok = 0.0, 0, False, False
        while not done:
            act, _ = best_model.predict(obs, deterministic=True)
            obs, r, dones, infos = test_env.step(act)
            ep_r += float(r[0])
            ep_l += 1
            done = bool(dones[0])
            ok = bool(infos[0].get("is_success", False))
            got_ok = got_ok or ok
            if done:
                final_ok = ok
        returns.append(ep_r)
        lengths.append(ep_l)
        any_ok.append(got_ok)
        end_ok.append(final_ok)

    test_env.close()
    summary = {
        "mean_return": round(float(np.mean(returns)), 2),
        "mean_length": round(float(np.mean(lengths)), 1),
        "grasp_success_rate": round(float(np.mean(any_ok)), 3),
        "sustained_hold_rate": round(float(np.mean(end_ok)), 3),
        "model_path": str(best_model_path),
        "vecnorm_path": str(best_vn_path),
    }
    print(f"[{mode.upper()} RESULT] {summary}")
    return summary


def plot_comparison(summary: dict[str, dict], out_png: Path) -> None:
    modes = list(summary.keys())
    grasp_sr = [summary[m]["grasp_success_rate"] * 100 for m in modes]
    hold_sr = [summary[m]["sustained_hold_rate"] * 100 for m in modes]

    x = np.arange(len(modes))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.bar(x - width / 2, grasp_sr, width, label="Grasp Achieved (%)")
    ax.bar(x + width / 2, hold_sr, width, label="Sustained Hold at End (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in modes])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Multi-Grasp Policy Benchmark on Circular Object")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save all 4 grasping techniques")
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--target-success", type=float, default=0.90)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--eval-freq", type=int, default=15_000)
    parser.add_argument("--modes", nargs="+", choices=GRASP_TECHNIQUES, default=list(GRASP_TECHNIQUES))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for idx, mode in enumerate(args.modes):
        summary[mode] = train_one_grasp(
            mode=mode,
            algo=args.algo,
            n_envs=args.n_envs,
            timesteps=args.timesteps,
            target_success=args.target_success,
            patience=args.patience,
            eval_freq=args.eval_freq,
            seed=args.seed + idx * 100,
        )

    summary_path = results_dir / "all_grasps_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_comparison(summary, results_dir / "all_grasps_comparison.png")
    print(f"\nSaved all 4 grasp policies and summary -> {summary_path}")


if __name__ == "__main__":
    main()
