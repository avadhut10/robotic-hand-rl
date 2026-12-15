"""
Train an RL policy (SAC or PPO) on RoboticHandEnv with parallel replicated hands (SubprocVecEnv),
optional live 3D evaluation viewer (--live-view), VecNormalize, and TensorBoard logging.

Usage:
    # Fast parallel training (4 replicated hands) + live 3D viewer during eval:
    python train.py --n-envs 4 --timesteps 200000 --live-view

    # PPO with 8 parallel hands (fastest on CPU):
    python train.py --algo ppo --n-envs 8 --timesteps 300000
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.robotic_hand_env import GRASP_TECHNIQUES, RoboticHandEnv


def make_env(seed: int, grasp_mode: str, render_mode: str | None = None):
    def _init():
        env = RoboticHandEnv(object_type="sphere", grasp_mode=grasp_mode, render_mode=render_mode)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL agent on RoboticHandEnv")
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel replicated hands")
    parser.add_argument("--grasp-mode", choices=["random", *GRASP_TECHNIQUES], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-freq", type=int, default=10_000, help="Total timesteps between evals")
    parser.add_argument("--live-view", action="store_true", help="Open MuJoCo viewer during periodic eval")
    args = parser.parse_args()

    logs_dir = PROJECT_DIR / "logs"
    models_dir = PROJECT_DIR / "models"
    ckpt_dir = models_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env_fns = [make_env(args.seed + i, args.grasp_mode) for i in range(args.n_envs)]
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    train_env = vec_cls(env_fns)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_render = "human" if args.live_view else None
    eval_env = DummyVecEnv([make_env(args.seed + 1000, args.grasp_mode, render_mode=eval_render)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    eval_freq_per_env = max(args.eval_freq // max(args.n_envs, 1), 1000)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir),
        log_path=str(logs_dir),
        eval_freq=eval_freq_per_env,
        n_eval_episodes=4,
        deterministic=True,
        render=args.live_view,
    )
    ckpt_callback = CheckpointCallback(
        save_freq=max(eval_freq_per_env * 2, 5_000),
        save_path=str(ckpt_dir),
        name_prefix=f"{args.algo}_hand",
        save_vecnormalize=True,
    )

    if args.algo == "sac":
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            buffer_size=150_000,
            batch_size=256,
            train_freq=1,
            gradient_steps=1,
            tau=0.005,
            gamma=0.99,
            learning_starts=2_000,
            tensorboard_log=str(logs_dir),
            seed=args.seed,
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
            seed=args.seed,
            verbose=1,
        )

    print(
        f"Starting {args.algo.upper()} training | n_envs={args.n_envs} parallel hands | "
        f"grasp_mode={args.grasp_mode} | timesteps={args.timesteps:,}"
    )
    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList([eval_callback, ckpt_callback]),
        tb_log_name=f"{args.algo}_{args.grasp_mode}_n{args.n_envs}",
        progress_bar=False,
    )

    model.save(str(models_dir / "final_model"))
    train_env.save(str(models_dir / "vec_normalize.pkl"))
    train_env.close()
    eval_env.close()
    print(f"Training complete! Saved models to {models_dir}")


if __name__ == "__main__":
    main()
