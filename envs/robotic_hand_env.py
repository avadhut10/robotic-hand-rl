"""
Custom Gymnasium environment for the 6-DOF anthropomorphic robotic hand in MuJoCo.
Focuses on a circular/spherical object with 4 distinct grasping techniques:
  - power:   5-finger full wrap (thumb + index, middle, ring, pinky)
  - tripod:  3-finger precision tripod (thumb + index + middle; ring/pinky relaxed open)
  - pinch:   2-finger precision pinch (thumb + index; other 3 fingers open)
  - lateral: side/key grasp (thumb + curled index; middle/ring/pinky tucked)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
from mujoco import viewer as mj_viewer
import numpy as np


GRASP_TECHNIQUES = ("power", "tripod", "pinch", "lateral")

OBJECT_CONFIG = {
    "sphere": {"body": "obj_sphere", "joint": "obj_sphere_joint", "site": "obj_sphere_site", "spawn_z": 0.095, "park": (0.50, -0.30, 0.03)},
    "cylinder": {"body": "obj_cylinder", "joint": "obj_cylinder_joint", "site": "obj_cylinder_site", "spawn_z": 0.110, "park": (0.50, 0.00, 0.045)},
    "box": {"body": "obj_box", "joint": "obj_box_joint", "site": "obj_box_site", "spawn_z": 0.092, "park": (0.50, 0.15, 0.03)},
    "flat": {"body": "obj_flat", "joint": "obj_flat_joint", "site": "obj_flat_site", "spawn_z": 0.100, "park": (0.50, -0.15, 0.035)},
}


class RoboticHandEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    FINGERTIP_SITES = (
        "thumb_tip",
        "index_tip",
        "middle_tip",
        "ring_tip",
        "pinky_tip",
    )

    def __init__(
        self,
        render_mode: str | None = None,
        max_episode_steps: int = 200,
        frame_skip: int = 10,
        object_type: str = "sphere",
        grasp_mode: str = "random",
    ) -> None:
        super().__init__()
        if object_type not in OBJECT_CONFIG:
            raise ValueError(f"object_type must be one of {tuple(OBJECT_CONFIG.keys())}")
        if grasp_mode != "random" and grasp_mode not in GRASP_TECHNIQUES:
            raise ValueError(f"grasp_mode must be 'random' or one of {GRASP_TECHNIQUES}")

        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.object_type = object_type
        self.grasp_mode = grasp_mode

        scene_path = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

        self._n_hand_joints = 16  # thumb_abd + 5 fingers * 3 joints
        self._n_actuators = self.model.nu  # 6 actuators
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        self._tip_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
            for name in self.FINGERTIP_SITES
        ]
        self._palm_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "palm_center"
        )

        self._obj_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, OBJECT_CONFIG[self.object_type]["site"]
        )
        self._obj_qpos_adrs = {
            name: int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, cfg["joint"])
                ]
            )
            for name, cfg in OBJECT_CONFIG.items()
        }

        self._active_grasp: str = "power"

        # Normalized continuous actions in [-1, 1] for 6 servo channels
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._n_actuators,), dtype=np.float32
        )

        # Observation: 16 qpos + 16 qvel + 3 obj_rel_palm + 3 mean_tip_to_obj + 4 technique_onehot = 42 dims
        obs_dim = self._n_hand_joints * 2 + 6 + len(GRASP_TECHNIQUES)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._step_count = 0
        self._renderer: mujoco.Renderer | None = None
        self._viewer: Any = None

    def _get_obs(self) -> np.ndarray:
        qpos = self.data.qpos[: self._n_hand_joints].copy()
        qvel = np.clip(self.data.qvel[: self._n_hand_joints].copy(), -10.0, 10.0)
        obj_pos = self.data.site_xpos[self._obj_site_id].copy()
        palm_pos = self.data.site_xpos[self._palm_site_id].copy()
        tip_positions = np.array([self.data.site_xpos[i] for i in self._tip_ids])

        obj_rel_palm = obj_pos - palm_pos
        mean_tip_to_obj = obj_pos - tip_positions.mean(axis=0)

        onehot = np.zeros(len(GRASP_TECHNIQUES), dtype=np.float32)
        onehot[GRASP_TECHNIQUES.index(self._active_grasp)] = 1.0

        return np.concatenate([qpos, qvel, obj_rel_palm, mean_tip_to_obj, onehot]).astype(
            np.float32
        )

    def _compute_reward(self, action: np.ndarray) -> tuple[float, dict[str, Any]]:
        obj_pos = self.data.site_xpos[self._obj_site_id]
        tip_positions = np.array([self.data.site_xpos[i] for i in self._tip_ids])
        dists = np.linalg.norm(tip_positions - obj_pos, axis=1)
        # dists: [0]=thumb, [1]=index, [2]=middle, [3]=ring, [4]=pinky
        thumb_dist = float(dists[0])
        # Actuator commands in [0, 1] normalized for posture shaping
        norm_ctrl = 0.5 * (action + 1.0)
        obj_on_palm = obj_pos[2] > 0.055

        if self._active_grasp == "power":
            # All 5 digits wrap around the circular object
            active_dist = float(dists[1:].mean())
            close_count = int(np.sum(dists[1:] < 0.060))
            in_grasp = (thumb_dist < 0.062) and (close_count >= 3) and obj_on_palm
            posture_bonus = 0.0
        elif self._active_grasp == "tripod":
            # Thumb + Index + Middle grasp; Ring & Pinky stay open
            active_dist = float(dists[1:3].mean())
            in_grasp = (thumb_dist < 0.058) and (dists[1] < 0.058) and (dists[2] < 0.058) and obj_on_palm
            posture_bonus = -0.25 * float(norm_ctrl[4] + norm_ctrl[5])  # keep ring & pinky open
        elif self._active_grasp == "pinch":
            # Thumb + Index precision pinch; Middle, Ring, Pinky stay open
            active_dist = float(dists[1])
            in_grasp = (thumb_dist < 0.055) and (dists[1] < 0.055) and obj_on_palm
            posture_bonus = -0.25 * float(norm_ctrl[3] + norm_ctrl[4] + norm_ctrl[5])
        else:  # lateral
            # Thumb opposes side of curled Index; Middle, Ring, Pinky tucked
            active_dist = float(dists[1])
            in_grasp = (thumb_dist < 0.058) and (dists[1] < 0.062) and (norm_ctrl[0] > 0.4) and obj_on_palm
            posture_bonus = 0.15 * float(norm_ctrl[3] + norm_ctrl[4] + norm_ctrl[5])

        reach_reward = -2.0 * (thumb_dist + active_dist)
        grasp_bonus = 1.5 if in_grasp else 0.0

        dropped = bool(obj_pos[2] < 0.045)
        drop_penalty = -15.0 if dropped else 0.0
        action_penalty = -0.01 * float(np.sum(np.square(action)))

        reward = reach_reward + grasp_bonus + posture_bonus + drop_penalty + action_penalty

        info = {
            "is_success": in_grasp,
            "grasp_mode": self._active_grasp,
            "thumb_dist": thumb_dist,
            "active_dist": active_dist,
            "obj_z": float(obj_pos[2]),
            "dropped": dropped,
        }
        return reward, info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0

        requested_grasp = (options or {}).get("grasp_mode", self.grasp_mode)
        if requested_grasp == "random":
            idx = int(self.np_random.integers(0, len(GRASP_TECHNIQUES)))
            self._active_grasp = GRASP_TECHNIQUES[idx]
        else:
            self._active_grasp = requested_grasp

        # Park all objects away, then place active circular object on pedestal
        for name, cfg in OBJECT_CONFIG.items():
            adr = self._obj_qpos_adrs[name]
            px, py, pz = cfg["park"]
            self.data.qpos[adr : adr + 3] = [px, py, pz]
            self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]

        dx, dy = self.np_random.uniform(-0.005, 0.005, size=2)
        active_adr = self._obj_qpos_adrs[self.object_type]
        spawn_z = OBJECT_CONFIG[self.object_type]["spawn_z"]
        self.data.qpos[active_adr : active_adr + 3] = [0.00 + dx, -0.015 + dy, spawn_z]

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {"object_type": self.object_type, "grasp_mode": self._active_grasp}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        ctrl = self._ctrl_low + 0.5 * (action + 1.0) * (self._ctrl_high - self._ctrl_low)
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        obs = self._get_obs()
        reward, info = self._compute_reward(action)

        terminated = bool(info["dropped"])
        truncated = self._step_count >= self.max_episode_steps

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
