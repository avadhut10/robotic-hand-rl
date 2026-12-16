"""
Custom Gymnasium environment for the 6-DOF anthropomorphic robotic hand in MuJoCo.
Uses real MuJoCo contact detection (mj_contact), slew-rate smoothed servo actions,
surface-distance + contact rewards, and 56-dim observations (including ball velocity,
previous action, and per-digit contact flags).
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
BALL_RADIUS = 0.032

DIGIT_BODIES = {
    "thumb": ("thumb_proximal", "thumb_middle", "thumb_distal"),
    "index": ("index_proximal", "index_middle", "index_distal"),
    "middle": ("middle_proximal", "middle_middle", "middle_distal"),
    "ring": ("ring_proximal", "ring_middle", "ring_distal"),
    "pinky": ("pinky_proximal", "pinky_middle", "pinky_distal"),
}
DIGIT_NAMES = ("thumb", "index", "middle", "ring", "pinky")

OBJECT_CONFIG = {
    "sphere": {"body": "obj_sphere", "joint": "obj_sphere_joint", "geom": "obj_sphere_geom", "site": "obj_sphere_site", "spawn_pos": (-0.006, 0.035, 0.095), "park": (0.50, -0.30, 0.03)},
    "cylinder": {"body": "obj_cylinder", "joint": "obj_cylinder_joint", "geom": "obj_cylinder_geom", "site": "obj_cylinder_site", "spawn_pos": (-0.006, 0.035, 0.110), "park": (0.50, 0.00, 0.045)},
    "box": {"body": "obj_box", "joint": "obj_box_joint", "geom": "obj_box_geom", "site": "obj_box_site", "spawn_pos": (-0.006, 0.035, 0.092), "park": (0.50, 0.15, 0.03)},
    "flat": {"body": "obj_flat", "joint": "obj_flat_joint", "geom": "obj_flat_geom", "site": "obj_flat_site", "spawn_pos": (-0.006, 0.035, 0.100), "park": (0.50, -0.15, 0.035)},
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
        grasp_mode: str = "power",
        action_smoothing: float = 0.25,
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
        self.action_smoothing = action_smoothing

        scene_path = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

        self._n_hand_joints = 16
        self._n_actuators = self.model.nu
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
        self._obj_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, OBJECT_CONFIG[self.object_type]["geom"]
        )
        self._obj_qpos_adrs = {
            name: int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, cfg["joint"])
                ]
            )
            for name, cfg in OBJECT_CONFIG.items()
        }
        self._obj_dof_adr = int(
            self.model.jnt_dofadr[
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, OBJECT_CONFIG[self.object_type]["joint"]
                )
            ]
        )

        self._body_to_digit_idx: dict[int, int] = {}
        for d_idx, digit_name in enumerate(DIGIT_NAMES):
            for body_name in DIGIT_BODIES[digit_name]:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                self._body_to_digit_idx[bid] = d_idx

        self._active_grasp: str = "power"
        self._prev_action = np.zeros(self._n_actuators, dtype=np.float32)
        self._current_ctrl = self._ctrl_low.copy()

        # Normalized continuous actions in [-1, 1] for 6 servo channels
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._n_actuators,), dtype=np.float32
        )

        # Observation (56 dims):
        # 16 qpos + 16 qvel + 3 obj_rel_palm + 3 obj_lin_vel + 3 mean_tip_to_obj
        # + 6 prev_action + 5 digit_contacts + 4 grasp_onehot
        obs_dim = self._n_hand_joints * 2 + 3 + 3 + 3 + self._n_actuators + 5 + len(GRASP_TECHNIQUES)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._step_count = 0
        self._renderer: mujoco.Renderer | None = None
        self._viewer: Any = None

    def _get_digit_contacts(self) -> np.ndarray:
        contacts = np.zeros(5, dtype=np.float32)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            other = g2 if g1 == self._obj_geom_id else (g1 if g2 == self._obj_geom_id else -1)
            if other != -1:
                bid = int(self.model.geom_bodyid[other])
                if bid in self._body_to_digit_idx:
                    contacts[self._body_to_digit_idx[bid]] = 1.0
        return contacts

    def _get_obs(self) -> np.ndarray:
        qpos = self.data.qpos[: self._n_hand_joints].copy()
        qvel = np.clip(self.data.qvel[: self._n_hand_joints].copy(), -10.0, 10.0)
        obj_pos = self.data.site_xpos[self._obj_site_id].copy()
        obj_vel = np.clip(self.data.qvel[self._obj_dof_adr : self._obj_dof_adr + 3].copy(), -5.0, 5.0)
        palm_pos = self.data.site_xpos[self._palm_site_id].copy()
        tip_positions = np.array([self.data.site_xpos[i] for i in self._tip_ids])

        obj_rel_palm = obj_pos - palm_pos
        mean_tip_to_obj = obj_pos - tip_positions.mean(axis=0)
        digit_contacts = self._get_digit_contacts()

        onehot = np.zeros(len(GRASP_TECHNIQUES), dtype=np.float32)
        onehot[GRASP_TECHNIQUES.index(self._active_grasp)] = 1.0

        return np.concatenate(
            [
                qpos,
                qvel,
                obj_rel_palm,
                obj_vel,
                mean_tip_to_obj,
                self._prev_action,
                digit_contacts,
                onehot,
            ]
        ).astype(np.float32)

    def _compute_reward(self, action: np.ndarray) -> tuple[float, dict[str, Any]]:
        obj_pos = self.data.site_xpos[self._obj_site_id]
        tip_positions = np.array([self.data.site_xpos[i] for i in self._tip_ids])
        surf_dists = np.maximum(0.0, np.linalg.norm(tip_positions - obj_pos, axis=1) - BALL_RADIUS)
        contacts = self._get_digit_contacts()  # [thumb, index, middle, ring, pinky]

        obj_on_palm = bool(obj_pos[2] > 0.055)
        thumb_surf = float(surf_dists[0])
        n_contacts = int(contacts.sum())

        if self._active_grasp == "power":
            active_surf = float(surf_dists[1:].mean())
            in_grasp = (n_contacts >= 3) and obj_on_palm
        elif self._active_grasp == "tripod":
            active_surf = float(surf_dists[1:3].mean())
            tripod_contacts = int(contacts[0] + contacts[1] + contacts[2])
            in_grasp = (tripod_contacts >= 2) and (contacts[0] > 0) and obj_on_palm
        elif self._active_grasp == "pinch":
            active_surf = float(surf_dists[1])
            in_grasp = (contacts[0] > 0) and (contacts[1] > 0) and obj_on_palm
        else:  # lateral
            active_surf = float(surf_dists[1])
            in_grasp = (contacts[0] > 0) and (contacts[1] > 0) and obj_on_palm

        reach_reward = -1.5 * (thumb_surf + active_surf)
        contact_reward = 0.4 * float(n_contacts)
        hold_bonus = 2.0 if in_grasp else 0.0

        dropped = bool(obj_pos[2] < 0.045)
        drop_penalty = -5.0 if dropped else 0.0
        action_penalty = -0.01 * float(np.sum(np.square(action)))

        reward = reach_reward + contact_reward + hold_bonus + drop_penalty + action_penalty

        info = {
            "is_success": in_grasp,
            "grasp_mode": self._active_grasp,
            "n_contacts": n_contacts,
            "thumb_contact": bool(contacts[0] > 0),
            "thumb_surf_dist": thumb_surf,
            "active_surf_dist": active_surf,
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
        self._prev_action = np.zeros(self._n_actuators, dtype=np.float32)
        self._current_ctrl = self._ctrl_low.copy()

        requested_grasp = (options or {}).get("grasp_mode", self.grasp_mode)
        if requested_grasp == "random":
            idx = int(self.np_random.integers(0, len(GRASP_TECHNIQUES)))
            self._active_grasp = GRASP_TECHNIQUES[idx]
        else:
            self._active_grasp = requested_grasp

        # Park all objects away, then place active circular object in palm
        for name, cfg in OBJECT_CONFIG.items():
            adr = self._obj_qpos_adrs[name]
            px, py, pz = cfg["park"]
            self.data.qpos[adr : adr + 3] = [px, py, pz]
            self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]

        dx, dy = self.np_random.uniform(-0.004, 0.004, size=2)
        active_adr = self._obj_qpos_adrs[self.object_type]
        sx, sy, sz = OBJECT_CONFIG[self.object_type]["spawn_pos"]
        self.data.qpos[active_adr : active_adr + 3] = [sx + dx, sy + dy, sz]

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {"object_type": self.object_type, "grasp_mode": self._active_grasp}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        target_ctrl = self._ctrl_low + 0.5 * (action + 1.0) * (self._ctrl_high - self._ctrl_low)
        self._current_ctrl = (
            (1.0 - self.action_smoothing) * self._current_ctrl
            + self.action_smoothing * target_ctrl
        )
        self.data.ctrl[:] = self._current_ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        self._prev_action = action.copy()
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
