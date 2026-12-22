"""
Task A: Oracle grasp synthesis search (scripts/oracle_search.py).

For N train objects per tilt in {0, 45, 90, 135}, tests K=128 constant-ramp
configs (varying thumb_abd, thumb_flex, index, middle, ring, pinky separately).
Logs stable_grasp, dropped, broken, peak_force, mean_hold_force.
Reports oracle success per tilt and per family, best single config, and mean config.
Gate: oracle >= 75% overall.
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

from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def build_candidate_configs(k: int = 128, seed: int = 0) -> np.ndarray:
    """Build K normalized target configs in [-1, 1]^6 with diverse finger closures."""
    configs = [
        np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),   # constant_close
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),    # full_opp_close
        np.array([0.8, 0.7, 0.8, 0.8, 0.8, 0.8], dtype=np.float32),    # gentle_opp
        np.array([0.6, 0.5, 0.7, 0.7, 0.7, 0.7], dtype=np.float32),    # soft_opp
        np.array([0.3, 0.6, 1.0, 1.0, 0.5, 0.5], dtype=np.float32),    # index_mid_lead
        np.array([0.8, 0.6, 0.5, 0.5, 1.0, 1.0], dtype=np.float32),    # ring_pinky_lead
        np.array([-0.5, 0.8, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),   # low_abd_close
        np.array([0.0, 0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float32),    # mid_abd_close
    ]
    rng = np.random.default_rng(seed)
    abd_choices = np.array([-1.0, -0.4, 0.2, 0.6, 0.9, 1.0], dtype=np.float32)
    flex_choices = np.array([-0.2, 0.2, 0.5, 0.8, 1.0], dtype=np.float32)
    while len(configs) < k:
        cfg = np.array(
            [
                rng.choice(abd_choices),
                rng.choice(flex_choices),
                rng.choice(flex_choices),
                rng.choice(flex_choices),
                rng.choice(flex_choices),
                rng.choice(flex_choices),
            ],
            dtype=np.float32,
        )
        configs.append(cfg)
    return np.asarray(configs[:k], dtype=np.float32)


def rollout_config(
    env: RoboticHandEnvV2,
    cfg: np.ndarray,
    seed: int,
    tilt_deg: float,
    ramp_steps: int = 25,
) -> tuple[bool, bool, bool, float, float, str]:
    """Run one episode ramping from open (-1) to target cfg in [-1, 1]^6."""
    _, info = env.reset(seed=seed, options={"tilt_deg": tilt_deg})
    fam = info["object_type"]
    last_info = info
    for s in range(env.max_episode_steps):
        alpha = min(1.0, (s + 1) / float(ramp_steps))
        act = (-1.0 + alpha * (cfg + 1.0)).astype(np.float32)
        _, _, t, tr, info = env.step(act)
        last_info = info
        if t or tr:
            break
    return (
        bool(last_info.get("success_strict", False)),
        bool(last_info.get("broken", False)),
        bool(last_info.get("ever_dropped", False)),
        float(last_info.get("peak_force", 0.0)),
        float(last_info.get("mean_stable_force", 0.0)),
        fam,
    )


def _worker_eval(job: tuple) -> list[dict]:
    worker_id, episodes_for_worker, configs, pulse_max, act_force_limit = job
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        use_delta_actions=False,
        max_tilt_deg=135.0,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
        act_force_limit=act_force_limit,
    )
    out = []
    for seed, tilt in episodes_for_worker:
        cfg_succ = np.zeros(len(configs), dtype=bool)
        cfg_brk = np.zeros(len(configs), dtype=bool)
        cfg_drp = np.zeros(len(configs), dtype=bool)
        cfg_peak = np.zeros(len(configs), dtype=np.float32)
        cfg_hold = np.zeros(len(configs), dtype=np.float32)
        fam = ""
        for ci, cfg in enumerate(configs):
            ok, brk, drp, pf, hf, fam = rollout_config(env, cfg, seed, tilt)
            cfg_succ[ci] = ok
            cfg_brk[ci] = brk
            cfg_drp[ci] = drp
            cfg_peak[ci] = pf
            cfg_hold[ci] = hf
        out.append(
            {
                "seed": seed,
                "tilt": tilt,
                "family": fam,
                "oracle_ok": bool(np.any(cfg_succ)),
                "cfg_succ": cfg_succ.tolist(),
                "cfg_brk": cfg_brk.tolist(),
                "cfg_drp": cfg_drp.tolist(),
                "min_hold_force_ok": float(np.min(cfg_hold[cfg_succ])) if np.any(cfg_succ) else 0.0,
                "mean_peak_force": float(np.mean(cfg_peak)),
            }
        )
    env.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-tilt", type=int, default=200)
    parser.add_argument("--k-configs", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pulse-max", type=float, default=2.0)
    parser.add_argument("--act-force-limit", type=float, default=0.40)
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "oracle_search.json"))
    args = parser.parse_args()

    configs = build_candidate_configs(args.k_configs, seed=0)
    tilts = (0.0, 45.0, 90.0, 135.0)
    all_episodes = [(70000 + ti * 1000 + i, t) for ti, t in enumerate(tilts) for i in range(args.n_per_tilt)]

    chunks = [all_episodes[w::args.workers] for w in range(args.workers)]
    jobs = [(w, chunks[w], configs, args.pulse_max, args.act_force_limit) for w in range(args.workers) if chunks[w]]

    t0 = time.perf_counter()
    if len(jobs) == 1:
        res_nested = [_worker_eval(jobs[0])]
    else:
        with mp.Pool(processes=len(jobs)) as pool:
            res_nested = pool.map(_worker_eval, jobs)
    rows = [r for sub in res_nested for r in sub]
    dt = time.perf_counter() - t0

    # Aggregate
    succ_mat = np.array([r["cfg_succ"] for r in rows], dtype=np.float32)  # (N_tot, K)
    per_cfg_rate = succ_mat.mean(axis=0)
    best_idx = int(np.argmax(per_cfg_rate))
    oracle_overall = float(np.mean([r["oracle_ok"] for r in rows]))
    mean_cfg_rate = float(np.mean(per_cfg_rate))

    by_tilt = {}
    for t in tilts:
        sub = [r for r in rows if r["tilt"] == t]
        sub_mat = np.array([r["cfg_succ"] for r in sub], dtype=np.float32)
        by_tilt[str(int(t))] = {
            "n": len(sub),
            "oracle_succ": round(float(np.mean([r["oracle_ok"] for r in sub])), 4),
            "best_single_cfg_succ": round(float(np.max(sub_mat.mean(axis=0))), 4),
            "mean_cfg_succ": round(float(np.mean(sub_mat)), 4),
        }

    by_family = {}
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        sub_mat = np.array([r["cfg_succ"] for r in sub], dtype=np.float32)
        by_family[fam] = {
            "n": len(sub),
            "oracle_succ": round(float(np.mean([r["oracle_ok"] for r in sub])), 4),
            "best_single_cfg_succ": round(float(np.max(sub_mat.mean(axis=0))), 4),
            "mean_cfg_succ": round(float(np.mean(sub_mat)), 4),
        }

    summary = {
        "n_per_tilt": args.n_per_tilt,
        "total_episodes": len(rows),
        "k_configs": args.k_configs,
        "elapsed_s": round(dt, 2),
        "oracle_overall": round(oracle_overall, 4),
        "best_single_cfg_idx": best_idx,
        "best_single_cfg": configs[best_idx].round(3).tolist(),
        "best_single_cfg_succ": round(float(per_cfg_rate[best_idx]), 4),
        "mean_cfg_succ": round(mean_cfg_rate, 4),
        "by_tilt": by_tilt,
        "by_family": by_family,
        "gate_passed": oracle_overall >= 0.75,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
