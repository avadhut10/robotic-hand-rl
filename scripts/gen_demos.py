"""
Phase C1/C2: Parallel demonstration dataset generator (scripts/gen_demos.py).

Rolls out ReactiveGraspController with action-noise injection (storing CLEAN
corrective actions for recovery states), saves compressed .npz shards of
successful non-broken episodes (plus 10% failed episodes for analysis).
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


def _worker_collect(args: tuple) -> dict:
    worker_id, n_target_succ, base_seed, max_tilt_deg, pulse_max, noise_std, out_dir_str = args
    out_dir = Path(out_dir_str)
    rng = np.random.default_rng(base_seed + worker_id * 100000)

    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        blind=False,
        history_len=4,
        max_tilt_deg=max_tilt_deg,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
    )
    ctrl = ReactiveGraspController(ctrl_low=env._ctrl_low, ctrl_high=env._ctrl_high, use_teacher=True)

    succ_obs_s, succ_obs_t, succ_act, succ_rew, succ_done, succ_meta = [], [], [], [], [], []
    fail_obs_s, fail_act, fail_meta = [], [], []
    ep_succ_count = 0
    ep_total = 0

    while ep_succ_count < n_target_succ and ep_total < n_target_succ * 6:
        ep_seed = int(base_seed + worker_id * 100000 + ep_total)
        obs_s, info = env.reset(seed=ep_seed)
        ctrl.reset()

        ep_os, ep_ot, ep_a, ep_r, ep_d = [], [], [], [], []
        ep_success = False
        ep_broken = False

        for _ in range(env.max_episode_steps):
            obs_t = info["obs_teacher"]
            clean_act = ctrl.act(obs_t, grasp_mode=info["grasp_mode"])
            if noise_std > 0.0 and rng.random() < 0.5:
                exec_act = np.clip(clean_act + rng.normal(0.0, noise_std, size=clean_act.shape), -1.0, 1.0).astype(np.float32)
            else:
                exec_act = clean_act

            next_obs_s, rew, term, trunc, info = env.step(exec_act)
            done = bool(term or trunc)
            ep_os.append(obs_s.astype(np.float32))
            ep_ot.append(obs_t.astype(np.float32))
            ep_a.append(clean_act.astype(np.float32))
            ep_r.append(np.float32(rew))
            ep_d.append(done)

            ep_success = ep_success or bool(info["is_success"])
            ep_broken = ep_broken or bool(info["broken"])
            obs_s = next_obs_s
            if done:
                break

        ep_total += 1
        ot_last = info["obs_teacher"]
        meta_row = {
            "seed": ep_seed,
            "family": info["object_type"],
            "mode": info["grasp_mode"],
            "tilt_deg": float(env._target_tilt_deg),
            "size": ot_last[-22:-19].tolist(),
            "mass": float(ot_last[-19]),
            "friction": float(ot_last[-18]),
            "break_force": float(info["break_force"]),
            "success": ep_success,
            "broken": ep_broken,
            "steps": len(ep_os),
        }

        if ep_success and not ep_broken:
            succ_obs_s.append(np.asarray(ep_os, dtype=np.float32))
            succ_obs_t.append(np.asarray(ep_ot, dtype=np.float32))
            succ_act.append(np.asarray(ep_a, dtype=np.float32))
            succ_rew.append(np.asarray(ep_r, dtype=np.float32))
            succ_done.append(np.asarray(ep_d, dtype=bool))
            succ_meta.append(meta_row)
            ep_succ_count += 1
        elif rng.random() < 0.10:
            fail_obs_s.append(np.asarray(ep_os, dtype=np.float32))
            fail_act.append(np.asarray(ep_a, dtype=np.float32))
            fail_meta.append(meta_row)

    env.close()

    shard_path = out_dir / f"shard_{worker_id:02d}.npz"
    if succ_obs_s:
        ep_lengths = np.array([len(x) for x in succ_obs_s], dtype=np.int32)
        np.savez_compressed(
            shard_path,
            obs_student=np.concatenate(succ_obs_s, axis=0),
            obs_teacher=np.concatenate(succ_obs_t, axis=0),
            action=np.concatenate(succ_act, axis=0),
            reward=np.concatenate(succ_rew, axis=0),
            done=np.concatenate(succ_done, axis=0),
            ep_lengths=ep_lengths,
            meta_json=np.array(json.dumps(succ_meta)),
        )
    if fail_obs_s:
        fail_path = out_dir / f"failed_{worker_id:02d}.npz"
        np.savez_compressed(
            fail_path,
            obs_student=np.concatenate(fail_obs_s, axis=0),
            action=np.concatenate(fail_act, axis=0),
            meta_json=np.array(json.dumps(fail_meta)),
        )

    return {
        "worker": worker_id,
        "attempted": ep_total,
        "succeeded": ep_succ_count,
        "shard": str(shard_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-success", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--max-tilt-deg", type=float, default=135.0)
    parser.add_argument("--pulse-max", type=float, default=2.0)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "data" / "demos"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_worker = max(1, (args.target_success + args.workers - 1) // args.workers)

    t0 = time.perf_counter()
    jobs = [
        (w, per_worker, args.seed, args.max_tilt_deg, args.pulse_max, args.noise_std, str(out_dir))
        for w in range(args.workers)
    ]
    if args.workers == 1:
        results = [_worker_collect(jobs[0])]
    else:
        with mp.Pool(processes=args.workers) as pool:
            results = pool.map(_worker_collect, jobs)

    dt = time.perf_counter() - t0
    tot_att = sum(r["attempted"] for r in results)
    tot_succ = sum(r["succeeded"] for r in results)
    summary = {
        "target_success": args.target_success,
        "attempted": tot_att,
        "succeeded": tot_succ,
        "success_rate": round(tot_succ / max(1, tot_att), 4),
        "elapsed_s": round(dt, 2),
        "noise_std": args.noise_std,
        "max_tilt_deg": args.max_tilt_deg,
        "pulse_max": args.pulse_max,
        "workers": results,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
