"""
Train an RL policy (SAC or PPO) on RoboticHandEnv with:
  - SAC 1:1 UTD ratio (gradient_steps = n_envs) and norm_reward=False
  - Synced best_vec_normalize.pkl saved alongside best_model.zip
  - Automatic "train until ball is held" feedback loop (--target-success)
  - Parallel replicated hands (SubprocVecEnv) and TensorBoard logging

Usage:
    # Power grasp first (recommended curriculum) until >= 85% hold success:
    python train.py --algo sac --n-envs 4 --grasp-mode power --timesteps 500000 --target-success 0.85
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, sync_envs_normalization

from envs.robotic_hand_env import GRASP_TECHNIQUES, RoboticHandEnv


class SyncVecNormEvalCallback(EvalCallback):
    """EvalCallback that syncs VecNormalize stats, saves best_vec_normalize.pkl,
    and optionally stops training once target_success is held for N consecutive evals."""

    def __init__(
        self,
        *args,
        train_env: VecNormalize,
        best_vecnorm_path: Path,
        target_success: float | None = None,
        patience: int = 3,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.train_env = train_env
        self.best_vecnorm_path = best_vecnorm_path
        self.target_success = target_success
        self.patience = patience
        self._streak = 0
        self._last_best_reward = -np.inf

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            sync_envs_normalization(self.train_env, self.eval_env)

        continue_training = super()._on_step()

        if self.best_mean_reward > self._last_best_reward:
            self._last_best_reward = self.best_mean_reward
            self.train_env.save(str(self.best_vecnorm_path))

        if self.target_success is not None and self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if len(self.evaluations_successes) > 0:
                latest_sr = float(np.mean(self.evaluations_successes[-1]))
                if latest_sr >= self.target_success:
                    self._streak += 1
                    print(f"[Feedback Loop] Success={latest_sr:.0%} >= {self.target_success:.0%} (streak {self._streak}/{self.patience})")
                    if self._streak >= self.patience:
                        print(f"[Feedback Loop] Target success held for {self.patience} consecutive evals! Stopping training.")
                        return False
                else:
                    self._streak = 0

        return continue_training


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
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel replicated hands")
    parser.add_argument("--grasp-mode", choices=["random", *GRASP_TECHNIQUES], default="power")
    parser.add_argument("--target-success", type=float, default=0.85, help="Stop once eval success >= target (set <=0 to disable)")
    parser.add_argument("--patience", type=int, default=3, help="Consecutive evals meeting target_success before stopping")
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
    # norm_reward=False so SAC replay buffer rewards stay stationary
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    eval_render = "human" if args.live_view else None
    eval_env = DummyVecEnv([make_env(args.seed + 1000, args.grasp_mode, render_mode=eval_render)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    eval_freq_per_env = max(args.eval_freq // max(args.n_envs, 1), 1000)
    target_sr = args.target_success if args.target_success > 0 else None
    eval_callback = SyncVecNormEvalCallback(
        eval_env,
        train_env=train_env,
        best_vecnorm_path=models_dir / "best_vec_normalize.pkl",
        target_success=target_sr,
        patience=args.patience,
        best_model_save_path=str(models_dir),
        log_path=str(logs_dir),
        eval_freq=eval_freq_per_env,
        n_eval_episodes=5,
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
            buffer_size=200_000,
            batch_size=256,
            train_freq=1,
            gradient_steps=args.n_envs,  # 1:1 UTD ratio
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
        f"Starting {args.algo.upper()} training | n_envs={args.n_envs} | "
        f"grasp_mode={args.grasp_mode} | max_timesteps={args.timesteps:,} | "
        f"target_success={target_sr}"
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
