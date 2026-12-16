"""
Simultaneous 4-Hand Showcase:
Runs all 4 saved grasping policies (power, tripod, pinch, lateral) at the exact
same time on the circular ball, tiles them into a 2x2 grid with live contact HUD,
and saves results/all_4_grasps_grid.gif (plus optional --live OpenCV window).

Usage:
    python showcase_4_hands.py
    python showcase_4_hands.py --live
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.robotic_hand_env import GRASP_TECHNIQUES, RoboticHandEnv


def load_grasp_env_and_model(mode: str):
    grasp_dir = PROJECT_DIR / "models" / "grasps" / mode
    model_path = grasp_dir / "best_model.zip"
    vn_path = grasp_dir / "best_vec_normalize.pkl"

    # Fallback to root best_model if a specific grasp hasn't been trained yet
    if not model_path.exists():
        model_path = PROJECT_DIR / "models" / "best_model.zip"
        vn_path = PROJECT_DIR / "models" / "best_vec_normalize.pkl"
        if not vn_path.exists():
            vn_path = PROJECT_DIR / "models" / "vec_normalize.pkl"

    base_env = DummyVecEnv([lambda m=mode: RoboticHandEnv(render_mode="rgb_array", object_type="sphere", grasp_mode=m)])
    env = VecNormalize.load(str(vn_path), base_env) if vn_path.exists() else base_env
    if isinstance(env, VecNormalize):
        env.training = False
        env.norm_reward = False

    try:
        model = SAC.load(str(model_path), env=env)
    except Exception:
        model = PPO.load(str(model_path), env=env)
    return env, model


def annotate_frame(frame: np.ndarray, mode: str, info: dict) -> np.ndarray:
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (480, 360))
    ok = bool(info.get("is_success", False))
    contacts = int(info.get("n_contacts", 0))
    color = (0, 220, 80) if ok else (0, 180, 255)
    status = "HOLDING" if ok else "REACHING"

    cv2.rectangle(bgr, (0, 0), (480, 38), (20, 20, 25), -1)
    cv2.putText(bgr, f"{mode.upper()} | Contacts: {contacts} | {status}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-hand simultaneous grasping showcase")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--live", action="store_true", help="Display live 2x2 OpenCV window")
    args = parser.parse_args()

    runners = {mode: load_grasp_env_and_model(mode) for mode in GRASP_TECHNIQUES}
    obs_map = {mode: env.reset() for mode, (env, _) in runners.items()}
    info_map = {mode: {} for mode in GRASP_TECHNIQUES}

    gif_frames: list[np.ndarray] = []
    for step in range(args.steps):
        tiles = []
        for mode in GRASP_TECHNIQUES:
            env, model = runners[mode]
            act, _ = model.predict(obs_map[mode], deterministic=True)
            obs, _, dones, infos = env.step(act)
            obs_map[mode] = obs
            info_map[mode] = infos[0]
            raw = env.envs[0].render()
            tiles.append(annotate_frame(raw, mode, infos[0]))
            if dones[0]:
                obs_map[mode] = env.reset()

        top = np.hstack([tiles[0], tiles[1]])
        bot = np.hstack([tiles[2], tiles[3]])
        grid = np.vstack([top, bot])

        if step % 2 == 0:
            gif_frames.append(grid)
        if args.live:
            cv2.imshow("4-Hand Simultaneous Grasp Showcase", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    for env, _ in runners.values():
        env.close()
    if args.live:
        cv2.destroyAllWindows()

    out_gif = PROJECT_DIR / "results" / "all_4_grasps_grid.gif"
    imageio.mimsave(out_gif, gif_frames, fps=20)
    print(f"Saved 4-hand simultaneous showcase -> {out_gif} ({len(gif_frames)} frames)")


if __name__ == "__main__":
    main()
