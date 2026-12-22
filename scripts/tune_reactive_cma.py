"""
Item 3: CMA-ES tuning of ReactiveGraspController (scripts/tune_reactive_cma.py).

Tunes 10 controller parameters on success_strict over 100 train episodes
at --spec hw and chosen --act-force-limit (no RL).
Gate: >= 70% strict, broken <= 5%. Reports dropped vs unheld per tilt.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from controllers.reactive_grasp import ReactiveGraspController
from envs.robotic_hand_env_v2 import RoboticHandEnvV2

PARAM_SPEC = [
    ("abd_round", 0.30, 1.20, 1.10),
    ("abd_box", 0.20, 1.20, 0.90),
    ("thumb_delay", 0.0, 15.0, 3.0),
    ("index_mid_delay", 0.0, 20.0, 10.0),
    ("approach_speed", 0.02, 0.06, 0.055),
    ("f_lock", 0.25, 1.50, 0.85),
    ("load_gain", 1.5, 6.0, 3.5),
    ("slip_gain", 0.5, 4.0, 1.5),
    ("f_cap_frac", 0.35, 0.75, 0.50),
    ("squeeze_step", 0.015, 0.05, 0.028),
]


def vec_to_params(u: np.ndarray) -> dict[str, float]:
    # u in [0, 1]^D -> physical parameter dict
    uc = np.clip(u, 0.0, 1.0)
    return {name: float(lo + uc[i] * (hi - lo)) for i, (name, lo, hi, _) in enumerate(PARAM_SPEC)}


def init_u() -> np.ndarray:
    return np.array([(init - lo) / (hi - lo) for _, lo, hi, init in PARAM_SPEC], dtype=np.float64)


def _eval_candidate(job: tuple) -> tuple[float, dict]:
    u, n_episodes, spec, flim, use_teacher = job
    params = vec_to_params(u)
    env = RoboticHandEnvV2(
        object_type="random", grasp_mode="power", split="train",
        procedural=True, domain_rand=True, force_sensor=True,
        history_len=4, use_delta_actions=True,
        act_force_limit=flim, spec=spec,
    )
    ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=use_teacher, params=params)
    fs_slice = slice(-env._frame_dim + 19, -env._frame_dim + 24)

    n_succ, n_brk, n_drp, n_unh = 0, 0, 0, 0
    by_tilt: dict[str, list[tuple[bool, bool, bool, bool]]] = {"0-30": [], "30-60": [], "60-90": []}
    for i in range(n_episodes):
        obs, info = env.reset(seed=50000 + i)
        ctrl.reset()
        tilt = float(info["tilt_deg"])
        last_info = info
        for _ in range(env.max_episode_steps):
            inp = info["obs_teacher"] if use_teacher else obs
            act = ctrl.act(inp, grasp_mode=info["grasp_mode"], force_sensor_slice=fs_slice)
            obs, _, t, tr, last_info = env.step(act)
            if t or tr:
                break
        is_b = bool(last_info.get("broken", False))
        is_d = (not is_b) and bool(last_info.get("ever_dropped", False) or last_info.get("dropped", False))
        is_s = (not is_b) and (not is_d) and bool(last_info.get("success_strict", False))
        is_u = (not is_b) and (not is_d) and (not is_s)
        n_brk += int(is_b); n_drp += int(is_d); n_succ += int(is_s); n_unh += int(is_u)
        tb = "0-30" if tilt < 30.0 else ("30-60" if tilt < 60.0 else "60-90")
        by_tilt[tb].append((is_s, is_b, is_d, is_u))
    env.close()

    succ_r = n_succ / n_episodes
    brk_r = n_brk / n_episodes
    # Penalize broken > 5% strongly
    score = succ_r - 2.0 * max(0.0, brk_r - 0.05)
    tilt_bd = {
        k: {
            "n": len(v),
            "success_strict": round(float(np.mean([x[0] for x in v])), 4) if v else 0.0,
            "broken": round(float(np.mean([x[1] for x in v])), 4) if v else 0.0,
            "dropped": round(float(np.mean([x[2] for x in v])), 4) if v else 0.0,
            "unheld": round(float(np.mean([x[3] for x in v])), 4) if v else 0.0,
        }
        for k, v in by_tilt.items()
    }
    return score, {
        "success_strict": round(succ_r, 4),
        "broken": round(brk_r, 4),
        "dropped": round(n_drp / n_episodes, 4),
        "unheld": round(n_unh / n_episodes, 4),
        "by_tilt": tilt_bd,
        "params": params,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=str, default="hw", choices=["full", "hw"])
    parser.add_argument("--act-force-limit", type=float, default=0.30)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--gens", type=int, default=12)
    parser.add_argument("--popsize", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--deployable", action="store_true", help="Use force_sensor instead of teacher forces")
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "tuned_reactive_cma.json"))
    args = parser.parse_args()

    use_teacher = not args.deployable
    dim = len(PARAM_SPEC)
    mean = init_u()
    sigma = 0.22
    C = np.eye(dim)
    mu = max(2, args.popsize // 3)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    mu_eff = 1.0 / np.sum(weights ** 2)
    c_cov = 2.0 / ((dim + 1.41) ** 2)
    rng = np.random.default_rng(42)

    best_score = -1e9
    best_info = {}
    t0 = time.perf_counter()

    with mp.Pool(processes=min(args.workers, args.popsize)) as pool:
        for g in range(1, args.gens + 1):
            A = np.linalg.cholesky(C + 1e-8 * np.eye(dim))
            cand_u = [np.clip(mean + sigma * (A @ rng.normal(size=dim)), 0.0, 1.0) for _ in range(args.popsize)]
            if g == 1:
                cand_u[0] = mean.copy()
            jobs = [(u, args.episodes, args.spec, args.act_force_limit, use_teacher) for u in cand_u]
            results = pool.map(_eval_candidate, jobs, chunksize=1)
            scores = np.array([r[0] for r in results])
            order = np.argsort(-scores)

            if scores[order[0]] > best_score:
                best_score = float(scores[order[0]])
                best_info = results[order[0]][1]

            top_u = np.array([cand_u[i] for i in order[:mu]])
            new_mean = weights @ top_u
            diffs = (top_u - mean) / max(sigma, 1e-6)
            C = (1.0 - c_cov) * C + c_cov * (diffs.T @ np.diag(weights) @ diffs)
            mean = new_mean
            sigma = max(0.05, sigma * 0.92)
            print(
                f"gen {g:2d}/{args.gens} | gen_best_succ={results[order[0]][1]['success_strict']*100:5.1f}% "
                f"brk={results[order[0]][1]['broken']*100:4.1f}% | overall_best={best_info['success_strict']*100:5.1f}%",
                flush=True,
            )

    gate = best_info["success_strict"] >= 0.70 and best_info["broken"] <= 0.05
    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "spec": args.spec,
        "act_force_limit": args.act_force_limit,
        "use_teacher": use_teacher,
        "gate_passed": gate,
        "best": best_info,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
