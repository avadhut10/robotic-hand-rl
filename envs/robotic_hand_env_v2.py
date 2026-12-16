"""
Honest, contact-verified Gymnasium environment (v2) for the 6-actuator anthropomorphic
robotic hand in MuJoCo.

Key v2 features:
  - True normal-force contact detection via mj_contactForce (>= 0.2 N)
  - N=25 consecutive control steps (0.5s) required for is_success
  - Gravity tilt (0..180 deg) + random external force pulses (xfrc_applied)
  - Tilt-independent termination: ball > 8 cm from palm_center
  - Delta-position control + 1 deg quantization + JOINT_DEADBAND + ACT_FORCE_LIMIT
  - Surface-gap reach (mj_geomDistance) + contact + thumb-opposition reward
  - Deployable obs (40 dims) + optional privileged_contacts (+6 dims)
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


DIGITS = ("thumb", "index", "middle", "ring", "pinky")
GRASP_MODES = ("power", "tripod", "pinch", "lateral")
PAD_GEOMS = ("thumb_pad", "index_pad", "middle_pad", "ring_pad", "pinky_pad")
TIP_SITES = ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")

OBJECT_CONFIG = {
    "sphere": {"body": "obj_sphere", "joint": "obj_sphere_joint", "geom": "obj_sphere_geom", "site": "obj_sphere_site", "spawn_pos": (-0.002, -0.008, 0.088), "park": (0.50, -0.30, 0.03)},
    "cylinder": {"body": "obj_cylinder", "joint": "obj_cylinder_joint", "geom": "obj_cylinder_geom", "site": "obj_cylinder_site", "spawn_pos": (-0.002, -0.008, 0.105), "park": (0.50, 0.00, 0.045)},
    "box": {"body": "obj_box", "joint": "obj_box_joint", "geom": "obj_box_geom", "site": "obj_box_site", "spawn_pos": (-0.002, -0.008, 0.088), "park": (0.50, 0.15, 0.03)},
    "flat": {"body": "obj_flat", "joint": "obj_flat_joint", "geom": "obj_flat_geom", "site": "obj_flat_site", "spawn_pos": (-0.002, -0.008, 0.095), "park": (0.50, -0.15, 0.035)},
}


def contact_summary(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_geom_id: int,
    min_force: float = 0.2,
) -> tuple[dict[str, float], float, list[str]]:
    """Return per-digit normal forces (N), palm normal force (N), and digits >= min_force."""
    forces = {k: 0.0 for k in DIGITS}
    palm = 0.0
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if obj_geom_id not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == obj_geom_id else c.geom1
        body = model.body(model.geom_bodyid[other]).name
        mujoco.mj_contactForce(model, data, i, f6)
        fn = max(0.0, float(f6[0]))
        if body == "palm":
            palm += fn
        else:
            for k in DIGITS:
                if body.startswith(k):
                    forces[k] += fn
    touching = [k for k, v in forces.items() if v >= min_force]
    return forces, palm, touching


class RoboticHandEnvV2(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        max_episode_steps: int = 200,
        frame_skip: int = 10,
        object_type: str = "sphere",
        grasp_mode: str = "power",
        privileged_contacts: bool = False,
        max_tilt_deg: float = 0.0,
        pulse_range: tuple[float, float] = (0.0, 0.0),
        domain_rand: bool = False,
        act_force_limit: float = 0.40,
        deadband_rad: float = 0.015,
        use_thumb_opp_reward: bool = True,
        use_delta_actions: bool = True,
    ) -> None:
        super().__init__()
        if object_type != "random" and object_type not in OBJECT_CONFIG:
            raise ValueError(f"Invalid object_type: {object_type}")
        if grasp_mode != "random" and grasp_mode not in GRASP_MODES:
            raise ValueError(f"Invalid grasp_mode: {grasp_mode}")

        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.object_type = object_type
        self.grasp_mode = grasp_mode
        self.privileged_contacts = privileged_contacts
        self.max_tilt_deg = max_tilt_deg
        self.pulse_range = pulse_range
        self.domain_rand = domain_rand
        self.act_force_limit = act_force_limit
        self.deadband_rad = deadband_rad
        self.use_thumb_opp_reward = use_thumb_opp_reward
        self.use_delta_actions = use_delta_actions

        scene_path = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

        # Apply realistic actuator force limits
        self.model.actuator_forcerange[:, 0] = -act_force_limit
        self.model.actuator_forcerange[:, 1] = act_force_limit
        self._base_kp = self.model.actuator_gainprm[:, 0].copy()
        self._base_dof_damping = self.model.dof_damping[:16].copy()

        self._n_actuators = self.model.nu
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self._act_jnt_ids = self.model.actuator_trnid[:, 0].copy()
        self._act_qpos_adrs = self.model.jnt_qposadr[self._act_jnt_ids]

        self._pad_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in PAD_GEOMS
        ]
        self._tip_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s) for s in TIP_SITES
        ]
        self._palm_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "palm_center"
        )
        self._palm_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "palm"
        )

        self._obj_meta = {}
        for name, cfg in OBJECT_CONFIG.items():
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, cfg["body"])
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, cfg["geom"])
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, cfg["site"])
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, cfg["joint"])
            self._obj_meta[name] = {
                "body_id": bid,
                "geom_id": gid,
                "site_id": sid,
                "qpos_adr": int(self.model.jnt_qposadr[jid]),
                "dof_adr": int(self.model.jnt_dofadr[jid]),
                "base_size": self.model.geom_size[gid].copy(),
                "base_mass": float(self.model.body_mass[bid]),
                "base_friction": self.model.geom_friction[gid].copy(),
            }

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._n_actuators,), dtype=np.float32
        )

        # Deployable obs (40): 6 act_qpos + 6 prev_action + 3 obj_rel_palm + 3 obj_vel
        # + 15 tip_to_obj + 4 grasp_onehot + 3 gravity_palm
        obs_dim = 6 + 6 + 3 + 3 + 15 + len(GRASP_MODES) + 3
        if self.privileged_contacts:
            obs_dim += 6  # 5 digit forces + 1 palm force
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._active_obj = "sphere"
        self._active_grasp = "power"
        self._step_count = 0
        self._hold_steps = 0
        self._max_hold = 0
        self._target_ctrl = self._ctrl_low.copy()
        self._prev_action = np.zeros(self._n_actuators, dtype=np.float32)
        self._obs_queue: deque[np.ndarray] = deque(maxlen=4)
        self._obs_delay = 0
        self._action_delay = 0
        self._act_queue: deque[np.ndarray] = deque(maxlen=4)
        self._pulse_events: list[tuple[int, int, np.ndarray]] = []
        self._target_tilt_deg = 0.0
        self._target_tilt_az = 0.0
        self._instant_tilt = False
        self._renderer: mujoco.Renderer | None = None

    def _apply_gravity_tilt(self, tilt_deg: float, azimuth_rad: float) -> None:
        rad = np.deg2rad(tilt_deg)
        g = 9.81
        gx = g * np.sin(rad) * np.cos(azimuth_rad)
        gy = g * np.sin(rad) * np.sin(azimuth_rad)
        gz = -g * np.cos(rad)
        self.model.opt.gravity[:] = [gx, gy, gz]

    def _gravity_in_palm_frame(self) -> np.ndarray:
        palm_mat = self.data.xmat[self._palm_body_id].reshape(3, 3)
        g_world = self.model.opt.gravity
        g_norm = np.linalg.norm(g_world) + 1e-8
        return (palm_mat.T @ (g_world / g_norm)).astype(np.float32)

    def _evaluate_grasp(
        self, forces: dict[str, float], palm_force: float
    ) -> tuple[bool, int, float]:
        req_threshold = 0.20
        free_threshold = 0.05

        if self._active_grasp == "power":
            thumb_ok = forces["thumb"] >= req_threshold
            others = sum(forces[d] >= req_threshold for d in ("index", "middle", "ring", "pinky"))
            grasp_true = thumb_ok and (others >= 2)
            req_digits = sum(forces[d] >= req_threshold for d in DIGITS)
            forbidden_force = 0.0
        elif self._active_grasp == "tripod":
            grasp_true = all(forces[d] >= req_threshold for d in ("thumb", "index", "middle")) and all(
                forces[d] < free_threshold for d in ("ring", "pinky")
            )
            req_digits = sum(forces[d] >= req_threshold for d in ("thumb", "index", "middle"))
            forbidden_force = forces["ring"] + forces["pinky"]
        elif self._active_grasp == "pinch":
            grasp_true = (
                forces["thumb"] >= req_threshold
                and forces["index"] >= req_threshold
                and all(forces[d] < free_threshold for d in ("middle", "ring", "pinky"))
                and palm_force < free_threshold
            )
            req_digits = sum(forces[d] >= req_threshold for d in ("thumb", "index"))
            forbidden_force = forces["middle"] + forces["ring"] + forces["pinky"] + palm_force
        else:  # lateral
            grasp_true = (
                forces["thumb"] >= req_threshold
                and forces["index"] >= req_threshold
                and all(forces[d] < free_threshold for d in ("middle", "ring", "pinky"))
            )
            req_digits = sum(forces[d] >= req_threshold for d in ("thumb", "index"))
            forbidden_force = forces["middle"] + forces["ring"] + forces["pinky"]

        return grasp_true, min(req_digits, 4), float(forbidden_force)

    def _compute_raw_obs(self, forces: dict[str, float], palm_force: float) -> np.ndarray:
        meta = self._obj_meta[self._active_obj]
        act_qpos = self.data.qpos[self._act_qpos_adrs].copy()
        obj_pos = self.data.site_xpos[meta["site_id"]].copy()
        obj_vel = np.clip(self.data.qvel[meta["dof_adr"] : meta["dof_adr"] + 3].copy(), -5.0, 5.0)
        palm_pos = self.data.site_xpos[self._palm_site_id].copy()
        tip_positions = np.array([self.data.site_xpos[i] for i in self._tip_site_ids])

        if self.domain_rand:
            act_qpos = act_qpos + self.np_random.normal(0.0, 0.005, size=act_qpos.shape)
            obj_pos = obj_pos + self.np_random.normal(0.0, 0.002, size=obj_pos.shape)

        obj_rel_palm = obj_pos - palm_pos
        tip_to_obj = (obj_pos - tip_positions).reshape(-1)
        g_palm = self._gravity_in_palm_frame()

        onehot = np.zeros(len(GRASP_MODES), dtype=np.float32)
        onehot[GRASP_MODES.index(self._active_grasp)] = 1.0

        parts = [
            act_qpos,
            self._prev_action,
            obj_rel_palm,
            obj_vel,
            tip_to_obj,
            onehot,
            g_palm,
        ]
        if self.privileged_contacts:
            priv = np.array([forces[d] for d in DIGITS] + [palm_force], dtype=np.float32)
            parts.append(np.clip(priv, 0.0, 20.0))

        return np.concatenate(parts).astype(np.float32)

    def _compute_reward_and_info(
        self, action: np.ndarray, forces: dict[str, float], palm_force: float, touching: list[str]
    ) -> tuple[float, bool, dict[str, Any]]:
        meta = self._obj_meta[self._active_obj]
        obj_geom_id = meta["geom_id"]
        obj_pos = self.data.site_xpos[meta["site_id"]]
        palm_pos = self.data.site_xpos[self._palm_site_id]
        dist_from_palm = float(np.linalg.norm(obj_pos - palm_pos))
        dropped = dist_from_palm > 0.08

        # Surface gaps via mj_geomDistance
        gaps = np.array(
            [
                max(0.0, float(mujoco.mj_geomDistance(self.model, self.data, gid, obj_geom_id, 0.25, None)))
                for gid in self._pad_geom_ids
            ]
        )
        reach = -float(np.clip(gaps.mean(), 0.0, 0.25)) * 10.0  # scaled ~ [-2.5, 0]

        grasp_true, req_digits, forbidden_force = self._evaluate_grasp(forces, palm_force)
        if grasp_true and not dropped:
            self._hold_steps += 1
        else:
            self._hold_steps = 0
        self._max_hold = max(self._max_hold, self._hold_steps)
        is_success = self._hold_steps >= 25

        contact_rew = 0.25 * float(req_digits)

        # Thumb opposition: cos(angle) between thumb->ball and mean(fingers)->ball when ball within 6cm
        thumb_opp = 0.0
        if self.use_thumb_opp_reward and dist_from_palm < 0.06:
            tips = np.array([self.data.site_xpos[i] for i in self._tip_site_ids])
            v_thumb = obj_pos - tips[0]
            v_fingers = obj_pos - tips[1:].mean(axis=0)
            denom = (np.linalg.norm(v_thumb) * np.linalg.norm(v_fingers)) + 1e-8
            # Opposite directions -> dot product is -1; negate so opposition = +1
            thumb_opp = 0.25 * float(np.clip(-np.dot(v_thumb, v_fingers) / denom, -1.0, 1.0))

        grasp_rew = 1.0 if grasp_true else 0.0
        hold_rew = 0.025 * float(min(self._hold_steps, 25))
        smooth_pen = -0.02 * float(np.sum(np.square(action - self._prev_action)))
        action_l2 = -0.001 * float(np.sum(np.square(action)))
        forbid_pen = -0.25 * float(min(forbidden_force, 5.0))
        drop_pen = -10.0 if dropped else 0.0

        components = {
            "reach": reach,
            "contact": contact_rew,
            "thumb_opposition": thumb_opp,
            "grasp": grasp_rew,
            "hold": hold_rew,
            "smoothness": smooth_pen,
            "action_l2": action_l2,
            "forbidden_force": forbid_pen,
            "drop": drop_pen,
        }
        total_reward = float(sum(components.values()))

        info = {
            "is_success": is_success,
            "grasp_true": grasp_true,
            "hold_steps": self._hold_steps,
            "max_hold": self._max_hold,
            "n_digits": len(touching),
            "touching": touching,
            "total_normal_force": float(sum(forces.values())),
            "palm_force": float(palm_force),
            "dist_from_palm": dist_from_palm,
            "dropped": dropped,
            "grasp_mode": self._active_grasp,
            "object_type": self._active_obj,
            "reward_components": components,
        }
        return total_reward, dropped, info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0
        self._hold_steps = 0
        self._max_hold = 0
        self._prev_action = np.zeros(self._n_actuators, dtype=np.float32)
        self._target_ctrl = self._ctrl_low.copy()
        self._obs_queue.clear()
        self._act_queue.clear()

        opts = options or {}
        req_obj = opts.get("object_type", self.object_type)
        self._active_obj = (
            tuple(OBJECT_CONFIG.keys())[int(self.np_random.integers(0, len(OBJECT_CONFIG)))]
            if req_obj == "random"
            else req_obj
        )
        req_grasp = opts.get("grasp_mode", self.grasp_mode)
        self._active_grasp = (
            GRASP_MODES[int(self.np_random.integers(0, len(GRASP_MODES)))]
            if req_grasp == "random"
            else req_grasp
        )

        # Gravity tilt: start at 0 deg while hand closes (steps 0..35), then ramp to target tilt (steps 35..65)
        self._target_tilt_deg = float(opts.get("tilt_deg", self.np_random.uniform(0.0, self.max_tilt_deg)))
        self._target_tilt_az = float(opts.get("tilt_az", self.np_random.uniform(0.0, 2 * np.pi)))
        self._instant_tilt = bool(opts.get("instant_tilt", False))
        init_tilt = self._target_tilt_deg if self._instant_tilt else 0.0
        self._apply_gravity_tilt(init_tilt, self._target_tilt_az)

        # Schedule 1-2 external force pulses (0.1s = 5 control steps)
        self._pulse_events = []
        p_low, p_high = self.pulse_range
        if p_high > 0.0:
            n_pulses = int(self.np_random.integers(1, 3))
            for _ in range(n_pulses):
                start = int(self.np_random.integers(40, max(45, self.max_episode_steps - 35)))
                mag = float(self.np_random.uniform(p_low, p_high))
                vec = self.np_random.normal(size=3)
                vec /= np.linalg.norm(vec) + 1e-8
                self._pulse_events.append((start, start + 5, mag * vec))

        # Domain randomization
        self._obs_delay = int(self.np_random.integers(0, 3)) if self.domain_rand else 0
        self._action_delay = int(self.np_random.integers(0, 3)) if self.domain_rand else 0
        if self.domain_rand:
            kp_scale = self.np_random.uniform(0.8, 1.2, size=self._n_actuators)
            self.model.actuator_gainprm[:, 0] = self._base_kp * kp_scale
            damp_scale = self.np_random.uniform(0.8, 1.2, size=16)
            self.model.dof_damping[:16] = self._base_dof_damping * damp_scale
        else:
            self.model.actuator_gainprm[:, 0] = self._base_kp
            self.model.dof_damping[:16] = self._base_dof_damping

        # Park all objects, place active object with randomization
        for name, cfg in OBJECT_CONFIG.items():
            meta = self._obj_meta[name]
            adr = meta["qpos_adr"]
            self.data.qpos[adr : adr + 3] = cfg["park"]
            self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]

        ameta = self._obj_meta[self._active_obj]
        if self.domain_rand:
            if self._active_obj == "sphere":
                r = float(self.np_random.uniform(0.020, 0.032))
                self.model.geom_size[ameta["geom_id"]][0] = r
            self.model.body_mass[ameta["body_id"]] = float(self.np_random.uniform(0.03, 0.12))
            self.model.geom_friction[ameta["geom_id"]][0] = float(self.np_random.uniform(0.6, 1.6))
        else:
            self.model.geom_size[ameta["geom_id"]] = ameta["base_size"]
            self.model.body_mass[ameta["body_id"]] = ameta["base_mass"]
            self.model.geom_friction[ameta["geom_id"]] = ameta["base_friction"]

        sx, sy, sz = OBJECT_CONFIG[self._active_obj]["spawn_pos"]
        jitter = 0.015 if self.domain_rand else 0.004
        dx, dy = self.np_random.uniform(-jitter, jitter, size=2)
        yaw = float(self.np_random.uniform(-np.pi, np.pi))
        adr = ameta["qpos_adr"]
        self.data.qpos[adr : adr + 3] = [sx + dx, sy + dy, sz]
        self.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        mujoco.mj_forward(self.model, self.data)
        forces, palm_force, _ = contact_summary(self.model, self.data, ameta["geom_id"])
        obs = self._compute_raw_obs(forces, palm_force)
        for _ in range(4):
            self._obs_queue.append(obs.copy())
            self._act_queue.append(self._target_ctrl.copy())
        return obs, {"object_type": self._active_obj, "grasp_mode": self._active_grasp, "tilt_deg": self._target_tilt_deg}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        if self.use_delta_actions:
            candidate = np.clip(self._target_ctrl + 0.06 * action, self._ctrl_low, self._ctrl_high)
        else:
            candidate = self._ctrl_low + 0.5 * (action + 1.0) * (self._ctrl_high - self._ctrl_low)

        # Quantize to 1 degree and apply JOINT_DEADBAND
        step_rad = np.deg2rad(1.0)
        quantized = np.round(candidate / step_rad) * step_rad
        mask = np.abs(quantized - self._target_ctrl) >= self.deadband_rad
        self._target_ctrl = np.where(mask, quantized, self._target_ctrl)
        self._target_ctrl = np.clip(self._target_ctrl, self._ctrl_low, self._ctrl_high)

        self._act_queue.append(self._target_ctrl.copy())
        applied_ctrl = self._act_queue[-1 - min(self._action_delay, len(self._act_queue) - 1)]
        self.data.ctrl[:] = applied_ctrl

        # Post-grasp gravity tilt ramp (steps 35..65) so hand can close before inversion
        if not self._instant_tilt and self._target_tilt_deg > 0.0:
            ramp = float(np.clip((self._step_count - 35) / 30.0, 0.0, 1.0))
            self._apply_gravity_tilt(ramp * self._target_tilt_deg, self._target_tilt_az)

        # External disturbance pulses via xfrc_applied
        ameta = self._obj_meta[self._active_obj]
        self.data.xfrc_applied[ameta["body_id"], :] = 0.0
        for start, end, force_vec in self._pulse_events:
            if start <= self._step_count < end:
                self.data.xfrc_applied[ameta["body_id"], :3] = force_vec

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        forces, palm_force, touching = contact_summary(self.model, self.data, ameta["geom_id"])
        raw_obs = self._compute_raw_obs(forces, palm_force)
        self._obs_queue.append(raw_obs)
        obs = self._obs_queue[-1 - min(self._obs_delay, len(self._obs_queue) - 1)]

        reward, terminated, info = self._compute_reward_and_info(action, forces, palm_force, touching)
        self._prev_action = action.copy()
        truncated = self._step_count >= self.max_episode_steps
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
