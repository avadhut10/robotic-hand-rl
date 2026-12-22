"""
Gate B2 (scripts/gate_b2_check.py):
Replays chosen winning configs from data/demos_oracle_strict on 3 MORE fresh
pulse/delay draws. Requires dataset strict success >= 85%.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def _worker_replay(job: tuple) -> list[dict]:
    items, act_force_limit, r_reps, base_seed = job
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        use_delta_actions=False,
        max_tilt_deg=135.0,
        pulse_range=(0.5, 2.0),
        act_force_limit=act_force_limit,
    )
    rng = np.random.default_rng(base_seed)
    out = []
    for m in items:
        ep_seed = int(m["seed"])
        ep_tilt = float(m["tilt_deg"])
        cfg = np.asarray(m["win_cfg"], dtype=np.float32)
        for _ in range(r_reps):
            env.reset(seed=ep_seed, options={"tilt_deg": ep_tilt})
            env.resample_disturbances(rng)
            last_info = {}
            for s in range(env.max_episode_steps):
                alpha = min(1.0, (s + 1) / 25.0)
                act = (-1.0 + alpha * (cfg + 1.0)).astype(np.float32)
                _, _, t, tr, last_info = env.step(act)
                if t or tr:
                    break
            out.append(
                {
                    "succ": bool(last_info.get("success_strict", False)),
                    "brk": bool(last_info.get("broken", False)),
                    "drp": bool(last_info.get("ever_dropped", False)),
                }
            )
    env.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-dir", type=str, default=str(PROJECT_DIR / "data" / "demos_oracle_strict"))
    parser.add_argument("--max-episodes", type=int, default=300)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--act-force-limit", type=float, default=0.40)
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "gate_b2.json"))
    args = parser.parse_args()

    shards = sorted(Path(args.demo_dir).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz in {args.demo_dir}")
    metas = []
    for sp in shards:
        d = np.load(sp, allow_pickle=False)
        metas.extend(json.loads(str(d["meta_json"])))
    metas = metas[: args.max_episodes]

    chunks = [metas[w::args.workers] for w in range(args.workers)]
    jobs = [(c, args.act_force_limit, args.reps, 91000 + w * 1000) for w, c in enumerate(chunks) if c]
    if len(jobs) == 1:
        res = _worker_replay(jobs[0])
    else:
        with mp.Pool(processes=len(jobs)) as pool:
            res = [x for sub in pool.map(_worker_replay, jobs) for x in sub]

    succ_rate = float(np.mean([r["succ"] for r in res]))
    brk_rate = float(np.mean([r["brk"] for r in res]))
    drp_rate = float(np.mean([r["drp"] for r in res]))
    passed = succ_rate >= 0.85

    out = {
        "episodes_checked": len(metas),
        "fresh_reps_each": args.reps,
        "total_rollouts": len(res),
        "strict_success": round(succ_rate, 4),
        "broken": round(brk_rate, 4),
        "dropped": round(drp_rate, 4),
        "gate_b2_passed": passed,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
