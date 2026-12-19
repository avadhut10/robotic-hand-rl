"""
P1.3 Privileged SAC Teacher (scripts/train_privileged_teacher.py).

Trains SB3 SAC on the 67-dim teacher observation (incl. object size, mass,
friction, break_force, exact contact forces, pose, vel) on the TRAIN split
with excess-force and break penalties.

Evaluates on 100 train episodes every 50k steps:
  - Stops early if stable_grasp >= 70% and broken <= 5%
  - Stops early if stable_grasp < 50% at 400k steps
  - Caps at 600k steps
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR, text=True).strip()
    except Exception:
        return "unknown"


class TeacherObsWrapper(gym.Wrapper):
    """Exposes info['obs_teacher'] as the primary observation."""

    def __init__(self, env: RoboticHandEnvV2) -> None:
        super().__init__(env)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(env.teacher_obs_dim,), dtype=np.float32
        )

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return info["obs_teacher"].astype(np.float32), info

    def step(self, action):
        _, rew, term, trunc, info = self.env.step(action)
        return info["obs_teacher"].astype(np.float32), rew, term, trunc, info


def make_teacher_env(seed: int, rank: int, excess_w: float, break_pen: float):
    def _init():
        env = RoboticHandEnvV2(
            object_type="random",
            grasp_mode="power",
            split="train",
            procedural=True,
            domain_rand=True,
            force_sensor=True,
            history_len=1,
            max_tilt_deg=135.0,
            pulse_range=(0.5, 2.0),
            excess_force_weight=excess_w,
            break_penalty=break_pen,
        )
        env = TeacherObsWrapper(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def evaluate_teacher(
    model: SAC,
    vec_norm: VecNormalize,
    n_episodes: int = 100,
    excess_w: float = 0.05,
    break_pen: float = 15.0,
) -> dict:
    env = TeacherObsWrapper(
        RoboticHandEnvV2(
            object_type="random",
            grasp_mode="power",
            split="train",
            procedural=True,
            domain_rand=True,
            force_sensor=True,
            history_len=1,
            max_tilt_deg=135.0,
            pulse_range=(0.5, 2.0),
            excess_force_weight=excess_w,
            break_penalty=break_pen,
        )
    )
    stable_s, power_s, broken_s, dropped_s, hold_f, margin = [], [], [], [], [], []
    by_fam: dict[str, list[tuple[bool, bool, bool]]] = {}

    for i in range(n_episodes):
        obs, info = env.reset(seed=50000 + i)
        fam = info["object_type"]
        ep_st, ep_pw, ep_b, ep_d = False, False, False, False
        last_info = info
        for _ in range(env.unwrapped.max_episode_steps):
            norm_obs = vec_norm.normalize_obs(obs)
            act, _ = model.predict(norm_obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            ep_st = ep_st or bool(info["stable_grasp"])
            ep_pw = ep_pw or bool(info["power_grasp"])
            ep_b = ep_b or bool(info["broken"])
            ep_d = ep_d or bool(info["dropped"])
            last_info = info
            if term or trunc:
                break
        stable_s.append(float(ep_st))
        power_s.append(float(ep_pw))
        broken_s.append(float(ep_b))
        dropped_s.append(float(ep_d))
        hold_f.append(float(last_info.get("mean_hold_force", 0.0)))
        margin.append(float(last_info.get("force_margin", 0.0)))
        by_fam.setdefault(fam, []).append((ep_st, ep_b, ep_d))

    env.close()
    fam_table = {
        f: {
            "n": len(rows),
            "stable_grasp": round(float(np.mean([r[0] for r in rows])), 4),
            "broken": round(float(np.mean([r[1] for r in rows])), 4),
            "dropped": round(float(np.mean([r[2] for r in rows])), 4),
        }
        for f, rows in sorted(by_fam.items())
    }
    return {
        "episodes": n_episodes,
        "stable_grasp": round(float(np.mean(stable_s)), 4),
        "power_grasp": round(float(np.mean(power_s)), 4),
        "broken": round(float(np.mean(broken_s)), 4),
        "dropped": round(float(np.mean(dropped_s)), 4),
        "mean_hold_force_N": round(float(np.mean(hold_f)), 3),
        "force_margin_N": round(float(np.mean(margin)), 3),
        "by_family": fam_table,
    }


class TeacherGateCallback(BaseCallback):
    def __init__(self, eval_freq: int, eval_episodes: int, vec_norm: VecNormalize, out_dir: Path, excess_w: float, break_pen: float) -> None:
        super().__init__()
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.vec_norm = vec_norm
        self.out_dir = out_dir
        self.excess_w = excess_w
        self.break_pen = break_pen
        self.next_eval = eval_freq
        self.best_stable = -1.0
        self.history: list[dict] = []

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.eval_freq
        res = evaluate_teacher(self.model, self.vec_norm, self.eval_episodes, self.excess_w, self.break_pen)
        res["step"] = int(self.num_timesteps)
        self.history.append(res)
        print(
            f"[Teacher SAC step={self.num_timesteps:6d}] stable_grasp={res['stable_grasp']*100:5.1f}% "
            f"power_grasp={res['power_grasp']*100:5.1f}% broken={res['broken']*100:4.1f}% "
            f"dropped={res['dropped']*100:4.1f}% holdF={res['mean_hold_force_N']:.2f}N",
            flush=True,
        )
        if res["stable_grasp"] > self.best_stable:
            self.best_stable = res["stable_grasp"]
            self.model.save(str(self.out_dir / "best_model.zip"))
            self.vec_norm.save(str(self.out_dir / "vec_normalize.pkl"))

        (self.out_dir / "eval_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")

        if res["stable_grasp"] >= 0.70 and res["broken"] <= 0.05:
            print(f"[GATE PASSED] Reached stable_grasp={res['stable_grasp']*100:.1f}% >= 70% and broken={res['broken']*100:.1f}% <= 5%!", flush=True)
            return False
        if self.num_timesteps >= 400_000 and res["stable_grasp"] < 0.50:
            print(f"[EARLY STOP] stable_grasp={res['stable_grasp']*100:.1f}% < 50% at {self.num_timesteps} steps.", flush=True)
            return False
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--utd", type=float, default=0.5)
    parser.add_argument("--total-steps", type=int, default=600_000)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--excess-w", type=float, default=0.05)
    parser.add_argument("--break-pen", type=float, default=15.0)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "runs" / "p1_teacher_sac"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "git_hash": git_hash()}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    env_fns = [make_teacher_env(args.seed, i, args.excess_w, args.break_pen) for i in range(args.n_envs)]
    vec = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    vec_norm = VecNormalize(vec, norm_obs=True, norm_reward=False, clip_obs=10.0)

    grad_steps = max(1, int(round(args.n_envs * args.utd)))
    model = SAC(
        "MlpPolicy",
        vec_norm,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=5000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=grad_steps,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        verbose=0,
    )

    t0 = time.perf_counter()
    cb = TeacherGateCallback(args.eval_freq, args.eval_episodes, vec_norm, out_dir, args.excess_w, args.break_pen)
    model.learn(total_timesteps=args.total_steps, callback=cb)
    dt = time.perf_counter() - t0
    model.save(str(out_dir / "final_model.zip"))
    vec_norm.save(str(out_dir / "final_vec_normalize.pkl"))
    print(f"Completed in {dt:.1f}s -> {out_dir}")
    vec_norm.close()


if __name__ == "__main__":
    main()
