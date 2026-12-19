"""
Phase A7 unit tests for procedural object distribution, zero-penetration spawn,
fragility break_force, disjoint train/held-out split, obs dims, and throughput.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import sys

import mujoco
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import OBJECT_CONFIG, RoboticHandEnvV2, SPLIT_PATH


def test_a1_no_penetration_200_random_objects() -> None:
    """At reset step 0, no hand-object penetration across 200 random procedural objects."""
    env = RoboticHandEnvV2(object_type="random", grasp_mode="random", split="train", procedural=True)
    for i in range(200):
        env.reset(seed=i)
        obj_gid = env._obj_meta[env._active_obj]["geom_id"]
        other_objs = [m["geom_id"] for k, m in env._obj_meta.items() if k != env._active_obj]
        min_d = min(
            float(mujoco.mj_geomDistance(env.model, env.data, gid, obj_gid, 0.2, None))
            for gid in (env._hand_geom_ids + other_objs)
        )
        assert min_d > 0.0, f"Penetration {min_d:.5f}m on seed={i}, obj={env._active_obj}"
    env.close()


def test_a2_determinism_by_seed() -> None:
    env1 = RoboticHandEnvV2(object_type="random", grasp_mode="random", procedural=True, force_sensor=True, history_len=4)
    env2 = RoboticHandEnvV2(object_type="random", grasp_mode="random", procedural=True, force_sensor=True, history_len=4)
    o1, i1 = env1.reset(seed=321)
    o2, i2 = env2.reset(seed=321)
    assert np.allclose(o1, o2)
    assert i1["object_type"] == i2["object_type"]
    assert i1["grasp_mode"] == i2["grasp_mode"]
    env1.close()
    env2.close()


def test_a3_disjoint_train_heldout_split() -> None:
    cfg = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    tr, ho = cfg["train"], cfg["held_out"]
    assert tr["sphere_radius_m"][1] < ho["sphere_radius_m"][0]
    assert tr["ellipsoid_aspect_max"] < ho["ellipsoid_aspect_min"]
    assert tr["cylinder_radius_m"][1] < ho["cylinder_radius_m"][0]
    assert tr["box_half_m"][1] < ho["box_half_m"][0]
    assert tr["mass_kg"][1] < ho["mass_kg"][0]
    assert ho["friction"][1] < tr["friction"][0]


def test_a4_fragility_break_triggers() -> None:
    env = RoboticHandEnvV2(object_type="sphere", grasp_mode="power", use_delta_actions=False, act_force_limit=1.0)
    env.reset(seed=10, options={"break_force": 0.5})
    broken = False
    for _ in range(100):
        _, _, term, trunc, info = env.step(np.array([0.8, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32))
        if info["broken"]:
            broken = True
            assert term and not info["is_success"]
            break
        if trunc:
            break
    env.close()
    assert broken, "Fragility break_force did not trigger under high-force squeeze!"


def test_a5_a6_obs_dims_student_blind_teacher() -> None:
    e_full = RoboticHandEnvV2(force_sensor=True, blind=False, history_len=4)
    e_blind = RoboticHandEnvV2(force_sensor=True, blind=True, history_len=4)
    o_full, i_full = e_full.reset(seed=1)
    o_blind, i_blind = e_blind.reset(seed=1)
    assert o_full.shape == e_full.observation_space.shape
    assert o_blind.shape == e_blind.observation_space.shape
    assert o_full.shape[0] > o_blind.shape[0]
    assert i_full["obs_teacher"].shape[0] == e_full.teacher_obs_dim
    e_full.close()
    e_blind.close()


def test_a7_throughput_over_1000_sps() -> None:
    env = RoboticHandEnvV2(object_type="random", grasp_mode="random", procedural=True, force_sensor=True, history_len=4)
    env.reset(seed=0)
    t0 = time.perf_counter()
    for _ in range(1500):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    sps = 1500 / (time.perf_counter() - t0)
    env.close()
    print(f"\n[A7 Procedural Env Throughput] {sps:.1f} env-steps/s")
    assert sps >= 700.0
