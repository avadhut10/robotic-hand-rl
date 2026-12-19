"""
Render close-camera videos/GIFs for Step 2 deliverables:
1. held-out sphere
2. held-out box
3. flat (reference failure / thin object)
4. palm-down (180-deg tilt)
5. fragile object (low break_force showing force-capped hold)
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2
from scripts.train_step2_rl import SquashedGaussianActor


def make_close_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.01, 0.09]
    cam.distance = 0.24
    cam.azimuth = 135.0
    cam.elevation = -22.0
    return cam


@torch.no_grad()
def record_case(
    actor: SquashedGaussianActor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    name: str,
    object_type: str,
    split: str,
    tilt_deg: float,
    break_force: float | None,
    out_dir: Path,
) -> dict:
    env = RoboticHandEnvV2(
        render_mode="rgb_array",
        object_type=object_type,
        grasp_mode="power",
        split=split,
        procedural=True,
        domain_rand=False,
        force_sensor=True,
        blind=False,
        history_len=4,
        max_tilt_deg=tilt_deg,
        pulse_range=(0.0, 0.0),
    )
    opts = {"tilt_deg": tilt_deg}
    if break_force is not None:
        opts["break_force"] = break_force
    obs, info = env.reset(seed=9001, options=opts)
    cam = make_close_camera()
    renderer = mujoco.Renderer(env.model, height=360, width=480)

    frames = []
    ep_succ = False
    peak_f = 0.0
    stop_reason = "max_steps"
    steps_run = 0
    for step in range(180):
        x = ((obs - obs_mean) / obs_std).astype(np.float32)
        act, _ = actor.sample(torch.from_numpy(x).unsqueeze(0), deterministic=True)
        obs, _, term, trunc, info = env.step(act.squeeze(0).numpy())
        steps_run = step + 1
        ep_succ = ep_succ or bool(info["is_success"])
        peak_f = max(peak_f, float(info.get("peak_force", 0.0)))
        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render())
        if term or trunc:
            if info.get("broken"):
                stop_reason = "broken"
            elif info.get("dropped"):
                stop_reason = "dropped"
            else:
                stop_reason = "truncated"
            break

    renderer.close()
    env.close()

    gif_path = out_dir / f"{name}.gif"
    imageio.mimsave(gif_path, frames, fps=25, loop=0)
    return {
        "case": name,
        "object_type": object_type,
        "split": split,
        "tilt_deg": tilt_deg,
        "steps_run": steps_run,
        "stop_reason": stop_reason,
        "max_hold": int(info.get("max_hold", 0)),
        "break_force": round(float(info.get("break_force", 0.0)), 2),
        "success": ep_succ,
        "broken": bool(info.get("broken", False)),
        "peak_force_N": round(peak_f, 3),
        "gif": str(gif_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(PROJECT_DIR / "runs" / "step2_rl" / "D2_bc_init_sac_s42" / "actor.pt"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "results" / f"videos_step2_{ts}"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    actor = SquashedGaussianActor(obs_dim=int(ckpt["obs_dim"]), act_dim=6, hidden=256)
    if "log_std" in ckpt["state_dict"]:
        actor.load_state_dict(ckpt["state_dict"])
    else:
        actor.load_bc_weights(ckpt["state_dict"])
    actor.eval()

    cases = [
        ("train_sphere_45deg", "sphere", "train", 45.0, 15.0),
        ("train_box_45deg", "box", "train", 45.0, 15.0),
        ("heldout_sphere", "sphere", "held_out", 45.0, None),
        ("heldout_box", "box", "held_out", 45.0, None),
        ("flat_slab", "flat", "held_out", 0.0, None),
        ("palm_down_180", "sphere", "held_out", 180.0, None),
        ("fragile_low_force", "sphere", "held_out", 45.0, 3.0),
    ]
    for name, obj, sp, tilt, bf in cases:
        res = record_case(actor, ckpt["obs_mean"], ckpt["obs_std"], name, obj, sp, tilt, bf, out_dir)
        print(res)


if __name__ == "__main__":
    main()
