"""
Item 3: Robust search-based demonstrator (scripts/gen_search_demos.py).

Per sampled TRAIN object:
  1) Screen K=64 configs on 1 draw (using success_strict).
  2) Take top 8 strict-success configs (lowest mean_stable_force, then peak_force).
  3) Re-run each of the top 8 on R=3 FRESH pulse/delay draws.
  4) Pick config with max strict successes out of 3, tie-break lowest mean_stable_force,
     then lowest peak_force. Keep ONLY if >= 2/3 reps are strict success and 0/3 broke.
  5) Replay in delta-action space, saving obs_student, obs_teacher, action, reward, done, meta
     (incl. win_cfg for DAgger) to data/demos_oracle_strict/.
Target: 8,000 demos, time-boxed with --max-hours 3.0.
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
from scripts.oracle_search import build_candidate_configs, rollout_config


def _rollout_with_fresh_disturbances(
    env: RoboticHandEnvV2,
    cfg: np.ndarray,
    seed: int,
    tilt_deg: float,
    rng: np.random.Generator,
    ramp_steps: int = 25,
) -> tuple[bool, bool, float, float]:
    env.reset(seed=seed, options={"tilt_deg": tilt_deg})
    env.resample_disturbances(rng)
    last_info = {}
    for s in range(env.max_episode_steps):
        alpha = min(1.0, (s + 1) / float(ramp_steps))
        act = (-1.0 + alpha * (cfg + 1.0)).astype(np.float32)
        _, _, t, tr, last_info = env.step(act)
        if t or tr:
            break
    return (
        bool(last_info.get("success_strict", False)),
        bool(last_info.get("broken", False)),
        float(last_info.get("mean_stable_force", 0.0)),
        float(last_info.get("peak_force", 0.0)),
    )


def _worker_collect(args: tuple) -> dict:
    worker_id, target_succ, k_configs, base_seed, max_tilt_deg, pulse_max, act_force_limit, deadline, out_dir_str = args
    out_dir = Path(out_dir_str)
    configs = build_candidate_configs(k_configs, seed=0)
    rng = np.random.default_rng(base_seed + worker_id * 99991)

    env_abs = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        history_len=4,
        use_delta_actions=False,
        max_tilt_deg=max_tilt_deg,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
        act_force_limit=act_force_limit,
    )
    env_delta = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        history_len=4,
        use_delta_actions=True,
        max_tilt_deg=max_tilt_deg,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
        act_force_limit=act_force_limit,
    )

    succ_obs_s, succ_obs_t, succ_act, succ_rew, succ_done, succ_meta = [], [], [], [], [], []
    attempted = 0
    succeeded = 0
    ramp_steps = 25

    while succeeded < target_succ and attempted < target_succ * 4 and time.time() < deadline:
        ep_seed = base_seed + worker_id * 100000 + attempted
        attempted += 1

        _, init_info = env_abs.reset(seed=ep_seed)
        ep_tilt = float(init_info["tilt_deg"])

        # 1) Screen K configs on 1 draw
        screen_ok = []
        for ci, cfg in enumerate(configs):
            ok, brk, _, pf, sf, _ = rollout_config(env_abs, cfg, ep_seed, ep_tilt, ramp_steps=ramp_steps)
            if ok and not brk and sf > 0.0:
                screen_ok.append((sf, pf, ci))

        if not screen_ok:
            continue

        screen_ok.sort(key=lambda x: (x[0], x[1]))
        top8 = [ci for _, _, ci in screen_ok[:8]]

        # 2) Re-run top 8 on R=3 FRESH pulse/delay draws
        best_ci = None
        best_rank = None  # (-n_succ, mean_sf, mean_pf)
        for ci in top8:
            n_ok, n_brk = 0, 0
            sfs, pfs = [], []
            for _ in range(3):
                ok, brk, sf, pf = _rollout_with_fresh_disturbances(env_abs, configs[ci], ep_seed, ep_tilt, rng, ramp_steps=ramp_steps)
                n_ok += int(ok)
                n_brk += int(brk)
                sfs.append(sf)
                pfs.append(pf)
            if n_ok >= 2 and n_brk == 0:
                rank = (-n_ok, float(np.mean(sfs)), float(np.mean(pfs)))
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_ci = ci

        if best_ci is None:
            continue

        # 3) Replay winning config in delta-action space
        win_cfg = configs[best_ci]
        q_target_rad = env_delta._ctrl_low + 0.5 * (win_cfg + 1.0) * (env_delta._ctrl_high - env_delta._ctrl_low)
        obs_s, info = env_delta.reset(seed=ep_seed, options={"tilt_deg": ep_tilt})
        ep_os, ep_ot, ep_a, ep_r, ep_d = [], [], [], [], []
        last_info = info

        for s in range(env_delta.max_episode_steps):
            alpha = min(1.0, (s + 1) / float(ramp_steps))
            q_des = env_delta._ctrl_low + alpha * (q_target_rad - env_delta._ctrl_low)
            delta_act = np.clip((q_des - env_delta._target_ctrl) / 0.06, -1.0, 1.0).astype(np.float32)

            next_obs_s, rew, term, trunc, info = env_delta.step(delta_act)
            done = bool(term or trunc)
            ep_os.append(obs_s.astype(np.float32))
            ep_ot.append(info["obs_teacher"].astype(np.float32))
            ep_a.append(delta_act)
            ep_r.append(np.float32(rew))
            ep_d.append(done)
            obs_s = next_obs_s
            last_info = info
            if done:
                break

        if bool(last_info.get("success_strict", False)):
            succ_obs_s.append(np.asarray(ep_os, dtype=np.float32))
            succ_obs_t.append(np.asarray(ep_ot, dtype=np.float32))
            succ_act.append(np.asarray(ep_a, dtype=np.float32))
            succ_rew.append(np.asarray(ep_r, dtype=np.float32))
            succ_done.append(np.asarray(ep_d, dtype=bool))
            succ_meta.append(
                {
                    "seed": ep_seed,
                    "family": last_info["object_type"],
                    "tilt_deg": ep_tilt,
                    "mean_stable_force": float(last_info.get("mean_stable_force", 0.0)),
                    "peak_force": float(last_info.get("peak_force", 0.0)),
                    "cfg_idx": int(best_ci),
                    "win_cfg": win_cfg.tolist(),
                    "steps": len(ep_os),
                }
            )
            succeeded += 1

    env_abs.close()
    env_delta.close()

    shard_path = out_dir / f"shard_{worker_id:02d}.npz"
    if succ_obs_s:
        np.savez_compressed(
            shard_path,
            obs_student=np.concatenate(succ_obs_s, axis=0),
            obs_teacher=np.concatenate(succ_obs_t, axis=0),
            action=np.concatenate(succ_act, axis=0),
            reward=np.concatenate(succ_rew, axis=0),
            done=np.concatenate(succ_done, axis=0),
            ep_lengths=np.array([len(x) for x in succ_obs_s], dtype=np.int32),
            meta_json=np.array(json.dumps(succ_meta)),
        )
    return {"worker": worker_id, "attempted": attempted, "succeeded": succeeded, "meta": succ_meta}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-success", type=int, default=8000)
    parser.add_argument("--k-configs", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--max-tilt-deg", type=float, default=135.0)
    parser.add_argument("--pulse-max", type=float, default=2.0)
    parser.add_argument("--act-force-limit", type=float, default=0.40)
    parser.add_argument("--max-hours", type=float, default=3.0)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "data" / "demos_oracle_strict"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.max_hours * 3600.0
    per_worker = max(1, (args.target_success + args.workers - 1) // args.workers)
    jobs = [
        (w, per_worker, args.k_configs, args.seed, args.max_tilt_deg, args.pulse_max, args.act_force_limit, deadline, str(out_dir))
        for w in range(args.workers)
    ]

    t0 = time.perf_counter()
    if args.workers == 1:
        results = [_worker_collect(jobs[0])]
    else:
        with mp.Pool(processes=args.workers) as pool:
            results = pool.map(_worker_collect, jobs)
    dt = time.perf_counter() - t0

    all_meta = [m for r in results for m in r["meta"]]
    by_fam = {}
    for m in all_meta:
        by_fam.setdefault(m["family"], []).append(m["mean_stable_force"])

    summary = {
        "target_success": args.target_success,
        "attempted": sum(r["attempted"] for r in results),
        "succeeded": sum(r["succeeded"] for r in results),
        "elapsed_s": round(dt, 2),
        "k_configs": args.k_configs,
        "act_force_limit": args.act_force_limit,
        "counts_per_family": {f: len(v) for f, v in sorted(by_fam.items())},
        "mean_stable_force_per_family": {f: round(float(np.mean(v)), 3) for f, v in sorted(by_fam.items())},
        "mean_stable_force_overall": round(float(np.mean([m["mean_stable_force"] for m in all_meta])), 3) if all_meta else 0.0,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
