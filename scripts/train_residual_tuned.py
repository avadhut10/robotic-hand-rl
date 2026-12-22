"""
Item 4: Zero-init Residual SAC on top of CMA-ES tuned ReactiveGraspController
(scripts/train_residual_tuned.py). Run only after Item 3 gate passes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from controllers.reactive_grasp import ReactiveGraspController
from envs.robotic_hand_env_v2 import RoboticHandEnvV2


class TunedReactiveResidualWrapper(gym.Wrapper):
    def __init__(self, env: RoboticHandEnvV2, params: dict[str, float], use_teacher: bool = True, scale: float = 0.1) -> None:
        super().__init__(env)
        self.ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=use_teacher, params=params)
        self.use_teacher = use_teacher
        self.scale = scale
        self.fs_slice = slice(-env._frame_dim + 19, -env._frame_dim + 24)
        self._last_obs: np.ndarray | None = None
        self._last_info: dict = {}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.ctrl.reset()
        self._last_obs = obs
        self._last_info = info
        return obs, info

    def step(self, res_action: np.ndarray):
        inp = self._last_info["obs_teacher"] if self.use_teacher else self._last_obs
        a_base = self.ctrl.act(inp, grasp_mode=self._last_info["grasp_mode"], force_sensor_slice=self.fs_slice)
        a_exec = np.clip(a_base + self.scale * np.asarray(res_action, dtype=np.float32), -1.0, 1.0)
        obs, rew, term, trunc, info = self.env.step(a_exec)
        self._last_obs = obs
        self._last_info = info
        return obs, rew, term, trunc, info


def zero_init_sac_actor(model: SAC) -> None:
    with torch.no_grad():
        model.actor.mu.weight.zero_()
        model.actor.mu.bias.zero_()


def make_env(params: dict[str, float], spec: str, flim: float, use_teacher: bool, seed: int, rank: int):
    def _init():
        env = RoboticHandEnvV2(
            object_type="random", grasp_mode="power", split="train",
            procedural=True, domain_rand=True, force_sensor=True,
            history_len=4, act_force_limit=flim, spec=spec,
            excess_force_weight=0.05, break_penalty=15.0, align_stable_grasp=True,
        )
        w = TunedReactiveResidualWrapper(env, params, use_teacher=use_teacher, scale=0.1)
        w.reset(seed=seed + rank)
        return w
    return _init


def eval_policy(model: SAC, params: dict[str, float], spec: str, flim: float, use_teacher: bool, n_episodes: int = 100) -> dict:
    env = make_env(params, spec, flim, use_teacher, 50000, 0)()
    n_succ, n_brk, n_drp, n_unh = 0, 0, 0, 0
    for i in range(n_episodes):
        obs, info = env.reset(seed=50000 + i)
        last_info = info
        for _ in range(env.unwrapped.max_episode_steps):
            res_act, _ = model.predict(obs, deterministic=True)
            obs, _, t, tr, last_info = env.step(res_act)
            if t or tr:
                break
        if last_info.get("broken", False):
            n_brk += 1
        elif last_info.get("ever_dropped", False) or last_info.get("dropped", False):
            n_drp += 1
        elif last_info.get("success_strict", False):
            n_succ += 1
        else:
            n_unh += 1
    env.close()
    return {
        "episodes": n_episodes,
        "success_strict": round(n_succ / n_episodes, 4),
        "broken": round(n_brk / n_episodes, 4),
        "dropped": round(n_drp / n_episodes, 4),
        "unheld": round(n_unh / n_episodes, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuned-json", type=str, default=str(PROJECT_DIR / "results" / "tuned_reactive_cma.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "runs" / "p1_residual_tuned"))
    args = parser.parse_args()

    td = json.loads(Path(args.tuned_json).read_text(encoding="utf-8"))
    params = td["best"]["params"]
    spec = td["spec"]
    flim = float(td["act_force_limit"])
    use_teacher = bool(td["use_teacher"])

    all_res = []
    for seed in args.seeds:
        out_dir = Path(args.out_dir) / f"s{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        vec = SubprocVecEnv([make_env(params, spec, flim, use_teacher, seed, i) for i in range(args.n_envs)])
        model = SAC("MlpPolicy", vec, learning_rate=1e-4, buffer_size=200_000, learning_starts=2000, batch_size=256, gradient_steps=max(1, args.n_envs // 2), policy_kwargs=dict(net_arch=[256, 256]), seed=seed, verbose=0)
        zero_init_sac_actor(model)
        model.learn(total_timesteps=args.total_steps)
        model.save(str(out_dir / "final_model.zip"))
        res = eval_policy(model, params, spec, flim, use_teacher, n_episodes=100)
        res["seed"] = seed
        all_res.append(res)
        print(f"[Residual Tuned s={seed}] {res}", flush=True)
        vec.close()

    succs = [r["success_strict"] for r in all_res]
    ci = 1.96 * float(np.std(succs, ddof=1)) / np.sqrt(len(succs)) if len(succs) > 1 else 0.0
    summary = {"spec": spec, "act_force_limit": flim, "mean_success_strict": round(float(np.mean(succs)), 4), "ci95": round(ci, 4), "runs": all_res}
    (PROJECT_DIR / "results" / "residual_tuned_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
