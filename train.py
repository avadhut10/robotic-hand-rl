"""
Phase 1+ Training Script for robotic-hand-rl (MuJoCo + SB3 SAC / TD3 / PPO).
Logs every run to runs/<timestamp>_<algo>_<seed>/ with config.json, TensorBoard,
best_model.zip, and synced best_vecnormalize.pkl.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

# Restrict worker BLAS/OMP threads before importing torch/numpy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3 as sb3
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecNormalize,
    sync_envs_normalization,
)
import torch

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))


class SyncVecNormEvalCallback(EvalCallback):
    """EvalCallback that syncs VecNormalize stats, saves best_vecnormalize.pkl
    alongside best_model.zip, and supports optional target-success early stop."""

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
                    print(
                        f"[Feedback Loop] Success={latest_sr:.0%} >= {self.target_success:.0%} "
                        f"(streak {self._streak}/{self.patience})"
                    )
                    if self._streak >= self.patience:
                        print(f"[Feedback Loop] Target success held for {self.patience} evals! Stopping.")
                        return False
                else:
                    self._streak = 0

        return continue_training


def get_git_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(PROJECT_DIR), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def make_env(
    seed: int,
    env_version: str,
    grasp_mode: str,
    privileged_contacts: bool = False,
    object_type: str = "sphere",
    max_tilt_deg: float = 0.0,
    pulse_max: float = 0.0,
    domain_rand: bool = False,
):
    def _init():
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        if env_version == "v2":
            from envs.robotic_hand_env_v2 import RoboticHandEnvV2

            pulse_range = (0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0)
            env = RoboticHandEnvV2(
                object_type=object_type,
                grasp_mode=grasp_mode,
                privileged_contacts=privileged_contacts,
                max_tilt_deg=max_tilt_deg,
                pulse_range=pulse_range,
                domain_rand=domain_rand,
            )
        else:
            from envs.robotic_hand_env import RoboticHandEnv

            env = RoboticHandEnv(object_type="sphere", grasp_mode=grasp_mode)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL agent on RoboticHandEnv")
    parser.add_argument("--algo", choices=["sac", "td3", "ppo"], default="sac")
    parser.add_argument("--env-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--grasp-mode", default="power")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-steps", type=int, default=20_000)
    parser.add_argument("--utd", type=float, default=0.5, help="Updates-to-data ratio for SAC/TD3")
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--privileged-contacts", action="store_true")
    parser.add_argument("--object-type", default="sphere")
    parser.add_argument("--max-tilt-deg", type=float, default=0.0)
    parser.add_argument("--pulse-max", type=float, default=0.0)
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--target-success", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--resume", type=Path, default=None, help="Resume from an existing run directory")
    args = parser.parse_args()

    # Learner threads = 4 (workers use 1 thread each)
    torch.set_num_threads(4)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_DIR / "runs" / f"{timestamp}_{args.algo}_s{args.seed}"
    tb_dir = run_dir / "tb"
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = {
        **vars(args),
        "git_hash": get_git_hash(),
        "versions": {
            "mujoco": mujoco.__version__,
            "gymnasium": gym.__version__,
            "stable_baselines3": sb3.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "gradient_steps": max(1, int(args.n_envs * args.utd)),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    env_fns = [
        make_env(
            args.seed + i,
            args.env_version,
            args.grasp_mode,
            args.privileged_contacts,
            args.object_type,
            args.max_tilt_deg,
            args.pulse_max,
            args.domain_rand,
        )
        for i in range(args.n_envs)
    ]
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    base_train_env = vec_cls(env_fns)

    if args.resume is not None:
        vn_file = args.resume / "final_vecnormalize.pkl"
        if not vn_file.exists():
            vn_file = args.resume / "best_vecnormalize.pkl"
        train_env = VecNormalize.load(str(vn_file), base_train_env)
        train_env.training = True
        train_env.norm_reward = False
    else:
        train_env = VecNormalize(base_train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    eval_env = DummyVecEnv(
        [
            make_env(
                args.seed + 1000,
                args.env_version,
                args.grasp_mode,
                args.privileged_contacts,
                args.object_type,
                args.max_tilt_deg,
                args.pulse_max,
                args.domain_rand,
            )
        ]
    )
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    eval_freq_per_env = max(args.eval_freq // max(args.n_envs, 1), 500)
    target_sr = args.target_success if args.target_success > 0 else None
    eval_cb = SyncVecNormEvalCallback(
        eval_env,
        train_env=train_env,
        best_vecnorm_path=run_dir / "best_vecnormalize.pkl",
        target_success=target_sr,
        patience=args.patience,
        best_model_save_path=str(run_dir),
        log_path=str(run_dir),
        eval_freq=eval_freq_per_env,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(eval_freq_per_env * 2, 5_000),
        save_path=str(ckpt_dir),
        name_prefix=f"{args.algo}_{args.env_version}",
        save_vecnormalize=True,
    )

    grad_steps = max(1, int(args.n_envs * args.utd))
    policy_kwargs = dict(net_arch=[256, 256])
    algo_cls = {"sac": SAC, "td3": TD3, "ppo": PPO}[args.algo]

    if args.resume is not None:
        m_file = args.resume / "final_model.zip"
        if not m_file.exists():
            m_file = args.resume / "best_model.zip"
        model = algo_cls.load(
            str(m_file),
            env=train_env,
            device=args.device,
            tensorboard_log=str(tb_dir),
        )
    elif args.algo == "sac":
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            batch_size=256,
            train_freq=1,
            gradient_steps=grad_steps,
            learning_starts=min(10_000, max(1_000, args.total_steps // 4)),
            gamma=0.98,
            tau=0.005,
            ent_coef="auto",
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )
    elif args.algo == "td3":
        n_actions = train_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
        model = TD3(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            batch_size=256,
            train_freq=1,
            gradient_steps=grad_steps,
            learning_starts=min(10_000, max(1_000, args.total_steps // 4)),
            gamma=0.98,
            tau=0.005,
            action_noise=action_noise,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=256,
            gamma=0.98,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )

    print(
        f"Starting {args.algo.upper()} ({args.env_version}) | n_envs={args.n_envs} | "
        f"utd={args.utd} (grad_steps={grad_steps}) | total_steps={args.total_steps:,} | run_dir={run_dir.name}"
    )
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=args.total_steps,
        callback=CallbackList([eval_cb, ckpt_cb]),
        tb_log_name="sac" if args.algo == "sac" else args.algo,
        reset_num_timesteps=(args.resume is None),
        progress_bar=False,
    )
    elapsed = time.perf_counter() - t0
    sps = args.total_steps / max(elapsed, 1e-6)
    print(f"Completed {args.total_steps:,} steps in {elapsed:.1f}s ({sps:.1f} env-steps/s)")

    model.save(str(run_dir / "final_model"))
    train_env.save(str(run_dir / "final_vecnormalize.pkl"))
    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
