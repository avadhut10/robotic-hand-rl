"""
Unit tests T1-T7 for RoboticHandEnvV2 (must pass before any long training).
"""

from __future__ import annotations

import time
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def test_t1_constant_close_fails_power() -> None:
    """T1: constant-close baseline (thumb_abd=0, rest=1) -> is_success == False in power mode."""
    env = RoboticHandEnvV2(grasp_mode="power", use_delta_actions=False)
    env.reset(seed=0)
    action = np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    any_success = False
    for _ in range(200):
        _, _, term, trunc, info = env.step(action)
        any_success = any_success or bool(info["is_success"])
        if term or trunc:
            break
    env.close()
    assert not any_success, f"Constant-close falsely succeeded! Last info: {info}"


def test_t2_open_hand_drops_or_fails() -> None:
    """T2: open hand -> episode terminates or fails without success."""
    env = RoboticHandEnvV2(grasp_mode="power", max_tilt_deg=45.0)
    env.reset(seed=1, options={"tilt_deg": 45.0, "instant_tilt": True})
    action = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    terminated = False
    any_success = False
    for _ in range(200):
        _, _, term, trunc, info = env.step(action)
        terminated = terminated or term
        any_success = any_success or bool(info["is_success"])
        if term or trunc:
            break
    env.close()
    assert terminated and not any_success


def test_t3_determinism() -> None:
    """T3: same seed -> identical obs/reward for 200 steps."""
    rng = np.random.default_rng(123)
    actions = [rng.uniform(-1.0, 1.0, size=6).astype(np.float32) for _ in range(200)]

    def run_once():
        env = RoboticHandEnvV2(domain_rand=True, max_tilt_deg=30.0, pulse_range=(0.5, 1.5))
        obs0, _ = env.reset(seed=77)
        traj = [obs0]
        rews = []
        for a in actions:
            o, r, term, trunc, _ = env.step(a)
            traj.append(o)
            rews.append(r)
            if term or trunc:
                break
        env.close()
        return traj, rews

    t1, r1 = run_once()
    t2, r2 = run_once()
    assert len(t1) == len(t2)
    for a, b in zip(t1, t2):
        assert np.allclose(a, b)
    assert np.allclose(r1, r2)


def test_t4_obs_finite_random_10k() -> None:
    """T4: obs finite, correct shape, no NaN under random actions for 10k steps."""
    env = RoboticHandEnvV2(domain_rand=True, privileged_contacts=True)
    obs, _ = env.reset(seed=5)
    assert obs.shape == env.observation_space.shape
    for _ in range(10_000):
        obs, rew, term, trunc, _ = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)), "Non-finite obs!"
        assert np.isfinite(rew), "Non-finite reward!"
        assert obs.shape == env.observation_space.shape
        if term or trunc:
            obs, _ = env.reset()
    env.close()


def test_t5_gravity_tilt_180_palm_frame() -> None:
    """T5: gravity tilt 180 deg drops ball from open palm."""
    env = RoboticHandEnvV2(grasp_mode="power")
    obs, info = env.reset(seed=2, options={"tilt_deg": 180.0, "instant_tilt": True})
    # Gravity vector in palm frame should point opposite to 0-deg case
    g_palm_180 = obs[16:19]
    env.reset(seed=2, options={"tilt_deg": 0.0})
    g_palm_0 = env._gravity_in_palm_frame()
    assert np.dot(g_palm_180, g_palm_0) < -0.9, "Gravity tilt not applied in palm frame!"

    env.reset(seed=2, options={"tilt_deg": 180.0, "instant_tilt": True})
    terminated = False
    for _ in range(100):
        _, _, term, trunc, _ = env.step(np.zeros(6, dtype=np.float32))
        if term:
            terminated = True
            break
    env.close()
    assert terminated, "Ball did not leave palm under 180-deg tilt!"


def test_t6_throughput_benchmark() -> None:
    """T6: single-env throughput benchmark (prints env-steps/s)."""
    env = RoboticHandEnvV2()
    env.reset(seed=0)
    n_steps = 2000
    t0 = time.perf_counter()
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    dt = time.perf_counter() - t0
    sps = n_steps / dt
    env.close()
    print(f"\n[T6 Throughput] {sps:.1f} env-steps/s")
    assert sps > 300, f"Unexpectedly slow throughput: {sps:.1f} env-steps/s"


def test_t7_reward_components_sum() -> None:
    """T7: reward components sum to total reward; none NaN."""
    env = RoboticHandEnvV2(grasp_mode="power")
    env.reset(seed=9)
    for _ in range(50):
        _, rew, term, trunc, info = env.step(env.action_space.sample())
        comps = info["reward_components"]
        assert all(np.isfinite(v) for v in comps.values())
        assert np.isclose(sum(comps.values()), rew, atol=1e-5)
        if term or trunc:
            break
    env.close()
