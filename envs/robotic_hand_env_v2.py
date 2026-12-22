"""
Honest, contact-verified Gymnasium environment (v2) for the 6-actuator anthropomorphic
robotic hand in MuJoCo, extended with:
  - A1: Dynamic zero-penetration spawn_z (mj_geomDistance > 0 for all hand geoms)
  - A2: 5 procedural object families (sphere, ellipsoid, cylinder, box, flat) with
        mj_setConst inertia recomputation and fixed train/held-out split
  - A3: MODE_OBJECT_COMPAT compatibility sampling
  - A4: Object fragility (break_force, 3-step overload -> broken=True, force_margin)
  - A5: Realistic fingertip force sensor model (noise, quantization, 1-step lag)
  - A6: Student (deployable, optional --blind, 4-step history) vs. Teacher obs
"""

from __future__ import annotations

from collections import deque
import json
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
    "sphere": {"body": "obj_sphere", "joint": "obj_sphere_joint", "geom": "obj_sphere_geom", "site": "obj_sphere_site", "park": (0.50, -0.30, 0.03)},
    "ellipsoid": {"body": "obj_ellipsoid", "joint": "obj_ellipsoid_joint", "geom": "obj_ellipsoid_geom", "site": "obj_ellipsoid_site", "park": (0.50, 0.30, 0.035)},
    "cylinder": {"body": "obj_cylinder", "joint": "obj_cylinder_joint", "geom": "obj_cylinder_geom", "site": "obj_cylinder_site", "park": (0.50, 0.00, 0.045)},
    "box": {"body": "obj_box", "joint": "obj_box_joint", "geom": "obj_box_geom", "site": "obj_box_site", "park": (0.50, 0.15, 0.03)},
    "flat": {"body": "obj_flat", "joint": "obj_flat_joint", "geom": "obj_flat_geom", "site": "obj_flat_site", "park": (0.50, -0.15, 0.035)},
}

MODE_OBJECT_COMPAT: dict[str, tuple[str, ...]] = {
    "power": ("sphere", "ellipsoid", "cylinder", "box"),
    "tripod": (),
    "pinch": (),
    "lateral": (),
}
ACTIVE_GRASP_MODES: tuple[str, ...] = tuple(m for m, fams in MODE_OBJECT_COMPAT.items() if fams)

SPLIT_PATH = Path(__file__).resolve().parent.parent / "configs" / "object_split.json"
SPLIT_V2_PATH = Path(__file__).resolve().parent.parent / "configs" / "object_split_v2.json"
VALID_SPLITS = ("train", "held_out", "ood_size", "ood_mass", "ood_shape", "ood_friction", "ood_fragile")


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


def has_force_closure(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_geom_id: int,
    min_force: float = 0.2,
) -> bool:
    """True if thumb and >=1 other digit satisfy 2-contact friction-cone force closure."""
    pos_sum: dict[str, np.ndarray] = {}
    nrm_sum: dict[str, np.ndarray] = {}
    f_sum: dict[str, float] = {}
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if obj_geom_id not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == obj_geom_id else c.geom1
        body = model.body(model.geom_bodyid[other]).name
        digit = next((k for k in DIGITS if body.startswith(k)), None)
        if digit is None:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        fn = max(0.0, float(f6[0]))
        if fn <= 1e-6:
            continue
        # MuJoCo contact normal points from geom1 -> geom2
        n_into_obj = c.frame[:3].copy() if c.geom2 == obj_geom_id else -c.frame[:3].copy()
        pos_sum[digit] = pos_sum.get(digit, np.zeros(3)) + fn * c.pos
        nrm_sum[digit] = nrm_sum.get(digit, np.zeros(3)) + fn * n_into_obj
        f_sum[digit] = f_sum.get(digit, 0.0) + fn

    if f_sum.get("thumb", 0.0) < min_force:
        return False
    mu_eff = float(model.geom_friction[obj_geom_id][0])
    cos_alpha = float(np.cos(np.arctan(max(mu_eff, 1e-4))))

    p_t = pos_sum["thumb"] / f_sum["thumb"]
    n_t = nrm_sum["thumb"] / (np.linalg.norm(nrm_sum["thumb"]) + 1e-8)

    for d in ("index", "middle", "ring", "pinky"):
        if f_sum.get(d, 0.0) < min_force:
            continue
        p_d = pos_sum[d] / f_sum[d]
        n_d = nrm_sum[d] / (np.linalg.norm(nrm_sum[d]) + 1e-8)
        u = p_d - p_t
        dist = float(np.linalg.norm(u))
        if dist < 1e-4:
            continue
        u /= dist
        if float(np.dot(n_t, u)) >= cos_alpha and float(np.dot(n_d, -u)) >= cos_alpha:
            return True
    return False


class RoboticHandEnvV2(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        max_episode_steps: int = 200,
        frame_skip: int = 10,
        object_type: str = "sphere",
        grasp_mode: str = "power",
        split: str = "train",
        procedural: bool = False,
        privileged_contacts: bool = False,
        force_sensor: bool = False,
        blind: bool = False,
        history_len: int = 1,
        max_tilt_deg: float = 0.0,
        pulse_range: tuple[float, float] = (0.0, 0.0),
        domain_rand: bool = False,
        act_force_limit: float = 0.40,
        deadband_rad: float = 0.015,
        use_thumb_opp_reward: bool = True,
        use_delta_actions: bool = True,
        excess_force_weight: float = 0.0,
        break_penalty: float = 10.0,
        align_stable_grasp: bool = False,
        spec: str = "full",
    ) -> None:
        super().__init__()
        if object_type != "random" and object_type not in OBJECT_CONFIG:
            raise ValueError(f"Invalid object_type: {object_type}")
        if grasp_mode != "random" and grasp_mode not in GRASP_MODES:
            raise ValueError(f"Invalid grasp_mode: {grasp_mode}")
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split: {split}")
        if spec not in ("full", "hw"):
            raise ValueError(f"Invalid spec: {spec}")

        if spec == "hw":
            max_tilt_deg = min(max_tilt_deg, 90.0) if max_tilt_deg > 0.0 else 90.0
            pulse_range = (0.0, 1.0)
        self.spec = spec

        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.object_type = object_type
        self.grasp_mode = grasp_mode
        self.split = split
        self.procedural = procedural or domain_rand
        self.privileged_contacts = privileged_contacts
        self.force_sensor = force_sensor
        self.blind = blind
        self.history_len = max(1, history_len)
        self.max_tilt_deg = max_tilt_deg
        self.pulse_range = pulse_range
        self.domain_rand = domain_rand
        self.act_force_limit = act_force_limit
        self.deadband_rad = deadband_rad
        self.use_thumb_opp_reward = use_thumb_opp_reward
        self.use_delta_actions = use_delta_actions
        self.excess_force_weight = excess_force_weight
        self.break_penalty = break_penalty
        self.align_stable_grasp = align_stable_grasp

        self._split_cfg = {}
        if SPLIT_PATH.exists():
            self._split_cfg.update(json.loads(SPLIT_PATH.read_text(encoding="utf-8")))
        if SPLIT_V2_PATH.exists():
            self._split_cfg.update(json.loads(SPLIT_V2_PATH.read_text(encoding="utf-8")))
        self._sample_count = 0
        self._break_resampled_count = 0

        scene_path = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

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

        # Collect all hand collision geoms for zero-penetration spawn check (A1)
        obj_geom_names = {cfg["geom"] for cfg in OBJECT_CONFIG.values()}
        self._hand_geom_ids = [
            gid
            for gid in range(self.model.ngeom)
            if self.model.geom_contype[gid] > 0
            and self.model.geom(gid).name not in obj_geom_names
            and self.model.geom(gid).name != "floor"
        ]

        self._obj_meta = {}
        for name, cfg in OBJECT_CONFIG.items():
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, cfg["body"])
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, cfg["geom"])
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, cfg["site"])
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, cfg["joint"])
            self.model.geom_priority[gid] = 1
            self._obj_meta[name] = {
                "body_id": bid,
                "geom_id": gid,
                "site_id": sid,
                "qpos_adr": int(self.model.jnt_qposadr[jid]),
                "dof_adr": int(self.model.jnt_dofadr[jid]),
                "base_size": self.model.geom_size[gid].copy(),
                "base_mass": float(self.model.body_mass[bid]),
                "base_inertia": self.model.body_inertia[bid].copy(),
                "base_friction": self.model.geom_friction[gid].copy(),
            }

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._n_actuators,), dtype=np.float32
        )

        # Student single-frame dim:
        # 6 act_qpos + 6 prev_action + 4 grasp_onehot + 3 gravity_palm
        # + (5 force_sensor if force_sensor) + (21 obj_rel_palm + obj_vel + tip_to_obj if not blind)
        # + (6 privileged_contacts if privileged_contacts)
        frame_dim = 6 + 6 + len(GRASP_MODES) + 3
        if self.force_sensor:
            frame_dim += 5
        if not self.blind:
            frame_dim += 3 + 3 + 15
        if self.privileged_contacts:
            frame_dim += 6
        self._frame_dim = frame_dim
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(frame_dim * self.history_len,), dtype=np.float32
        )
        # Teacher dim = student_single_frame + 3 obj_size + 1 mass + 1 friction + 1 break_force + 6 exact forces + 10 pose/vel
        self.teacher_obs_dim = frame_dim + 3 + 1 + 1 + 1 + 6 + 10

        self._active_obj = "sphere"
        self._active_grasp = "power"
        self._break_force = 15.0
        self._overload_steps = 0
        self._broken = False
        self._peak_force = 0.0
        self._hold_forces: list[float] = []
        self._step_count = 0
        self._hold_steps = 0
        self._stable_hold_steps = 0
        self._max_hold = 0
        self._ever_dropped = False
        self._stable_forces = []
        self._ever_dropped = False
        self._stable_forces: list[float] = []
        self._target_ctrl = self._ctrl_low.copy()
        self._prev_action = np.zeros(self._n_actuators, dtype=np.float32)
        self._last_raw_forces = np.zeros(5, dtype=np.float32)
        self._obs_history: deque[np.ndarray] = deque(maxlen=self.history_len)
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
        self.model.opt.gravity[:] = [
            g * np.sin(rad) * np.cos(azimuth_rad),
            g * np.sin(rad) * np.sin(azimuth_rad),
            -g * np.cos(rad),
        ]

    def _gravity_in_palm_frame(self) -> np.ndarray:
        palm_mat = self.data.xmat[self._palm_body_id].reshape(3, 3)
        g_world = self.model.opt.gravity
        return (palm_mat.T @ (g_world / (np.linalg.norm(g_world) + 1e-8))).astype(np.float32)

    def _sample_object_params(self, family: str) -> tuple[np.ndarray, float, float, float]:
        cfg = self._split_cfg.get(self.split, {})
        if not self.procedural or not cfg:
            base = self._obj_meta[family]
            return base["base_size"].copy(), base["base_mass"], float(base["base_friction"][0]), 15.0

        if family == "sphere":
            lo, hi = cfg["sphere_radius_m"]
            r = float(self.np_random.uniform(lo, hi))
            size = np.array([r, r, r], dtype=np.float64)
        elif family == "ellipsoid":
            lo, hi = cfg["ellipsoid_axis_m"]
            a_max = float(cfg.get("ellipsoid_aspect_max", 1.5))
            a_min = float(cfg.get("ellipsoid_aspect_min", 1.0))
            for _ in range(50):
                axes = self.np_random.uniform(lo, hi, size=3)
                ratio = float(axes.max() / max(axes.min(), 1e-6))
                if a_min <= ratio <= a_max:
                    break
            size = axes
        elif family == "cylinder":
            r = float(self.np_random.uniform(*cfg["cylinder_radius_m"]))
            hh = float(self.np_random.uniform(*cfg["cylinder_half_h_m"]))
            size = np.array([r, hh, 0.0], dtype=np.float64)
        elif family == "box":
            size = self.np_random.uniform(*cfg["box_half_m"], size=3)
        else:  # flat
            hx, hy = self.np_random.uniform(*cfg["flat_half_xy_m"], size=2)
            hz = float(self.np_random.uniform(*cfg["flat_half_z_m"]))
            size = np.array([hx, hz, hy], dtype=np.float64)

        mass_range = (0.020, 0.080) if self.spec == "hw" else cfg["mass_kg"]
        mass = float(self.np_random.uniform(*mass_range))
        fric = float(self.np_random.uniform(*cfg["friction"]))
        p_max = float(self.pulse_range[1]) if self.pulse_range[1] > 0.0 else 2.0
        # P0.2: Feasibility-aware break_force >= 1.8 * F_need
        f_need = (mass * 9.81 + p_max) / (max(fric, 1e-3) * 3.0)
        min_bf = 1.8 * f_need

        def _draw_bf() -> float:
            if self.np_random.random() < float(cfg.get("fragile_prob", 0.25)):
                return float(self.np_random.uniform(*cfg["break_force_fragile_N"]))
            return float(self.np_random.uniform(*cfg["break_force_normal_N"]))

        bf = _draw_bf()
        self._sample_count += 1
        if bf < min_bf:
            self._break_resampled_count += 1
            for _ in range(20):
                bf = _draw_bf()
                if bf >= min_bf:
                    break
            if bf < min_bf:
                bf = min_bf
        return size, mass, fric, bf

    def _compute_no_penetration_z(self, obj_geom_id: int, qpos_adr: int, xy: tuple[float, float]) -> float:
        """A1: Compute spawn_z >= palm_top_z + half_z + 1mm with zero hand-object penetration."""
        palm_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "palm")
        if palm_geom_id == -1:
            # Fallback to palm_center + 0.02m
            z = float(self.data.site_xpos[self._palm_site_id][2]) + 0.025
        else:
            z = float(self.data.geom_xpos[palm_geom_id][2] + self.model.geom_size[palm_geom_id][2]) + 0.025

        for _ in range(40):
            self.data.qpos[qpos_adr : qpos_adr + 3] = [xy[0], xy[1], z]
            mujoco.mj_forward(self.model, self.data)
            min_d = min(
                float(mujoco.mj_geomDistance(self.model, self.data, h_gid, obj_geom_id, 0.2, None))
                for h_gid in self._hand_geom_ids
            )
            if min_d >= 0.001:
                return z
            z += max(0.001, -min_d + 0.0015)
        return z

    def _evaluate_grasp(self, forces: dict[str, float], palm_force: float) -> tuple[bool, int, float]:
        req_t, free_t = 0.20, 0.05
        if self._active_grasp == "power":
            thumb_ok = forces["thumb"] >= req_t
            others = sum(forces[d] >= req_t for d in ("index", "middle", "ring", "pinky"))
            grasp_true = thumb_ok and (others >= 2)
            req_digits = sum(forces[d] >= req_t for d in DIGITS)
            forbid = 0.0
        elif self._active_grasp == "tripod":
            grasp_true = all(forces[d] >= req_t for d in ("thumb", "index", "middle")) and all(
                forces[d] < free_t for d in ("ring", "pinky")
            )
            req_digits = sum(forces[d] >= req_t for d in ("thumb", "index", "middle"))
            forbid = forces["ring"] + forces["pinky"]
        elif self._active_grasp == "pinch":
            grasp_true = (
                forces["thumb"] >= req_t
                and forces["index"] >= req_t
                and all(forces[d] < free_t for d in ("middle", "ring", "pinky"))
                and palm_force < free_t
            )
            req_digits = sum(forces[d] >= req_t for d in ("thumb", "index"))
            forbid = forces["middle"] + forces["ring"] + forces["pinky"] + palm_force
        else:  # lateral
            grasp_true = (
                forces["thumb"] >= req_t
                and forces["index"] >= req_t
                and all(forces[d] < free_t for d in ("middle", "ring", "pinky"))
            )
            req_digits = sum(forces[d] >= req_t for d in ("thumb", "index"))
            forbid = forces["middle"] + forces["ring"] + forces["pinky"]
        return grasp_true, min(req_digits, 4), float(forbid)

    def _compute_student_frame(self, forces: dict[str, float], palm_force: float) -> np.ndarray:
        meta = self._obj_meta[self._active_obj]
        act_qpos = self.data.qpos[self._act_qpos_adrs].copy()
        if self.domain_rand:
            act_qpos = act_qpos + self.np_random.normal(0.0, 0.005, size=act_qpos.shape)

        g_palm = self._gravity_in_palm_frame()
        onehot = np.zeros(len(GRASP_MODES), dtype=np.float32)
        onehot[GRASP_MODES.index(self._active_grasp)] = 1.0

        parts = [act_qpos, self._prev_action, onehot, g_palm]

        if self.force_sensor:
            # A5: 1-step lagged, noisy (sigma=0.1N), quantized (0.05N) fingertip forces
            lagged = self._last_raw_forces.copy()
            noisy = np.maximum(0.0, lagged + self.np_random.normal(0.0, 0.1, size=5))
            quant = np.round(noisy / 0.05) * 0.05
            parts.append(np.clip(quant, 0.0, 25.0).astype(np.float32))
        self._last_raw_forces = np.array([forces[d] for d in DIGITS], dtype=np.float32)

        if not self.blind:
            obj_pos = self.data.site_xpos[meta["site_id"]].copy()
            obj_vel = np.clip(self.data.qvel[meta["dof_adr"] : meta["dof_adr"] + 3].copy(), -5.0, 5.0)
            palm_pos = self.data.site_xpos[self._palm_site_id].copy()
            tip_positions = np.array([self.data.site_xpos[i] for i in self._tip_site_ids])
            if self.domain_rand:
                obj_pos = obj_pos + self.np_random.normal(0.0, 0.002, size=obj_pos.shape)
            parts.extend([obj_pos - palm_pos, obj_vel, (obj_pos - tip_positions).reshape(-1)])

        if self.privileged_contacts:
            priv = np.array([forces[d] for d in DIGITS] + [palm_force], dtype=np.float32)
            parts.append(np.clip(priv, 0.0, 25.0))

        return np.concatenate(parts).astype(np.float32)

    def get_teacher_obs(self, forces: dict[str, float] | None = None, palm_force: float | None = None) -> np.ndarray:
        meta = self._obj_meta[self._active_obj]
        if forces is None or palm_force is None:
            forces, palm_force, _ = contact_summary(self.model, self.data, meta["geom_id"])
        student_frame = self._obs_history[-1] if self._obs_history else self._compute_student_frame(forces, palm_force)
        obj_size = self.model.geom_size[meta["geom_id"]].astype(np.float32)
        mass = np.array([self.model.body_mass[meta["body_id"]]], dtype=np.float32)
        fric = np.array([self.model.geom_friction[meta["geom_id"]][0]], dtype=np.float32)
        bf = np.array([self._break_force], dtype=np.float32)
        exact_f = np.array([forces[d] for d in DIGITS] + [palm_force], dtype=np.float32)
        pose = self.data.qpos[meta["qpos_adr"] : meta["qpos_adr"] + 7].astype(np.float32)
        vel = self.data.qvel[meta["dof_adr"] : meta["dof_adr"] + 3].astype(np.float32)
        return np.concatenate([student_frame, obj_size, mass, fric, bf, exact_f, pose, vel]).astype(np.float32)

    def _compute_reward_and_info(
        self, action: np.ndarray, forces: dict[str, float], palm_force: float, touching: list[str]
    ) -> tuple[float, bool, dict[str, Any]]:
        meta = self._obj_meta[self._active_obj]
        obj_geom_id = meta["geom_id"]
        obj_pos = self.data.site_xpos[meta["site_id"]]
        palm_pos = self.data.site_xpos[self._palm_site_id]
        dist_from_palm = float(np.linalg.norm(obj_pos - palm_pos))
        dropped = dist_from_palm > 0.08
        if dropped:
            self._ever_dropped = True

        # A4: Fragility check (any single digit > break_force for >= 3 consecutive steps)
        max_digit_f = max(forces.values())
        self._peak_force = max(self._peak_force, max_digit_f)
        if max_digit_f > self._break_force:
            self._overload_steps += 1
        else:
            self._overload_steps = 0
        if self._overload_steps >= 3:
            self._broken = True

        gaps = np.array(
            [
                max(0.0, float(mujoco.mj_geomDistance(self.model, self.data, gid, obj_geom_id, 0.25, None)))
                for gid in self._pad_geom_ids
            ]
        )
        reach = -float(np.clip(gaps.mean(), 0.0, 0.25)) * 10.0

        stress_active = (self._target_tilt_deg == 0.0 and not self._pulse_events) or (self._step_count >= 65)
        grasp_true, req_digits, forbidden_force = self._evaluate_grasp(forces, palm_force)
        if stress_active and grasp_true and not dropped and not self._broken:
            self._hold_steps += 1
            self._hold_forces.append(float(sum(forces.values())))
        elif not stress_active or not grasp_true or dropped or self._broken:
            self._hold_steps = 0
        self._max_hold = max(self._max_hold, self._hold_steps)
        power_grasp = (self._hold_steps >= 25) and (not self._broken)

        fc_ok = has_force_closure(self.model, self.data, obj_geom_id, min_force=0.20)
        if fc_ok and not dropped and not self._broken:
            self._stable_forces.append(float(sum(forces.values())))
        if stress_active and fc_ok and not dropped and not self._broken:
            self._stable_hold_steps += 1
        else:
            self._stable_hold_steps = 0
        stable_grasp = (self._stable_hold_steps >= 25) and (not self._broken)
        success_strict = bool((self._stable_hold_steps >= 25) and (not self._ever_dropped) and (not self._broken))
        is_success = stable_grasp if (self._target_tilt_deg > 0.0 or self._pulse_events) else power_grasp

        contact_rew = 0.25 * float(req_digits)
        thumb_opp = 0.0
        if self.use_thumb_opp_reward and dist_from_palm < 0.06:
            tips = np.array([self.data.site_xpos[i] for i in self._tip_site_ids])
            v_thumb = obj_pos - tips[0]
            v_fingers = obj_pos - tips[1:].mean(axis=0)
            denom = (np.linalg.norm(v_thumb) * np.linalg.norm(v_fingers)) + 1e-8
            thumb_opp = 0.25 * float(np.clip(-np.dot(v_thumb, v_fingers) / denom, -1.0, 1.0))

        if self.align_stable_grasp:
            grasp_rew = 1.0 if fc_ok else 0.0
            hold_rew = 0.025 * float(min(self._stable_hold_steps, 25))
        else:
            grasp_rew = 1.0 if grasp_true else 0.0
            hold_rew = 0.025 * float(min(self._hold_steps, 25))
        smooth_pen = -0.02 * float(np.sum(np.square(action - self._prev_action)))
        action_l2 = -0.001 * float(np.sum(np.square(action)))
        forbid_pen = -0.25 * float(min(forbidden_force, 5.0))
        fric = max(float(self.model.geom_friction[obj_geom_id][0]), 1e-3)
        f_need = float((self.model.body_mass[meta["body_id"]] * 9.81 + 2.0) / (fric * 3.0))
        excess_pen = -self.excess_force_weight * max(0.0, float(sum(forces.values())) - f_need)
        drop_pen = -10.0 if dropped else 0.0
        break_pen = -self.break_penalty if self._broken else 0.0

        components = {
            "reach": reach,
            "contact": contact_rew,
            "thumb_opposition": thumb_opp,
            "grasp": grasp_rew,
            "hold": hold_rew,
            "smoothness": smooth_pen,
            "action_l2": action_l2,
            "forbidden_force": forbid_pen,
            "excess_force": excess_pen,
            "drop": drop_pen,
            "break": break_pen,
        }
        total_reward = float(sum(components.values()))
        terminated = dropped or self._broken

        info = {
            "is_success": is_success,
            "power_grasp": power_grasp,
            "stable_grasp": stable_grasp,
            "success_strict": success_strict,
            "ever_dropped": self._ever_dropped,
            "force_closure": fc_ok,
            "stable_hold_steps": self._stable_hold_steps,
            "grasp_true": grasp_true,
            "hold_steps": self._hold_steps,
            "max_hold": self._max_hold,
            "n_digits": len(touching),
            "touching": touching,
            "total_normal_force": float(sum(forces.values())),
            "mean_hold_force": float(np.mean(self._hold_forces)) if self._hold_forces else 0.0,
            "mean_stable_force": float(np.mean(self._stable_forces)) if self._stable_forces else 0.0,
            "peak_force": float(self._peak_force),
            "break_force": float(self._break_force),
            "force_margin": float(self._break_force - self._peak_force),
            "broken": self._broken,
            "palm_force": float(palm_force),
            "dist_from_palm": dist_from_palm,
            "dropped": dropped,
            "grasp_mode": self._active_grasp,
            "object_type": self._active_obj,
            "reward_components": components,
        }
        return total_reward, terminated, info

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
        self._stable_hold_steps = 0
        self._max_hold = 0
        self._ever_dropped = False
        self._stable_forces = []
        self._ever_dropped = False
        self._stable_forces: list[float] = []
        self._overload_steps = 0
        self._broken = False
        self._peak_force = 0.0
        self._hold_forces = []
        self._prev_action = np.zeros(self._n_actuators, dtype=np.float32)
        self._target_ctrl = self._ctrl_low.copy()
        self._last_raw_forces = np.zeros(5, dtype=np.float32)
        self._obs_history.clear()
        self._obs_queue.clear()
        self._act_queue.clear()

        opts = options or {}
        req_grasp = opts.get("grasp_mode", self.grasp_mode)
        self._active_grasp = (
            ACTIVE_GRASP_MODES[int(self.np_random.integers(0, len(ACTIVE_GRASP_MODES)))]
            if req_grasp == "random"
            else req_grasp
        )

        req_obj = opts.get("object_type", self.object_type)
        if req_obj == "random":
            compat = MODE_OBJECT_COMPAT[self._active_grasp]
            split_fams = self._split_cfg.get(self.split, {}).get("families")
            if split_fams:
                filtered = tuple(f for f in compat if f in split_fams)
                if filtered:
                    compat = filtered
            self._active_obj = compat[int(self.np_random.integers(0, len(compat)))]
        else:
            self._active_obj = req_obj

        self._target_tilt_deg = float(opts.get("tilt_deg", self.np_random.uniform(0.0, self.max_tilt_deg)))
        self._target_tilt_az = float(opts.get("tilt_az", self.np_random.uniform(0.0, 2 * np.pi)))
        self._instant_tilt = bool(opts.get("instant_tilt", False))
        init_tilt = self._target_tilt_deg if self._instant_tilt else 0.0
        self._apply_gravity_tilt(init_tilt, self._target_tilt_az)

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

        self._obs_delay = int(self.np_random.integers(0, 3)) if self.domain_rand else 0
        self._action_delay = int(self.np_random.integers(0, 3)) if self.domain_rand else 0
        if self.domain_rand:
            self.model.actuator_gainprm[:, 0] = self._base_kp * self.np_random.uniform(0.8, 1.2, size=self._n_actuators)
            self.model.dof_damping[:16] = self._base_dof_damping * self.np_random.uniform(0.8, 1.2, size=16)
        else:
            self.model.actuator_gainprm[:, 0] = self._base_kp
            self.model.dof_damping[:16] = self._base_dof_damping

        ameta = self._obj_meta[self._active_obj]
        size, mass, fric, bf = self._sample_object_params(self._active_obj)
        if "friction" in opts:
            fric = float(opts["friction"])
        self._break_force = float(opts.get("break_force", bf))
        self.model.geom_size[ameta["geom_id"]] = size
        self.model.body_mass[ameta["body_id"]] = mass
        self.model.geom_friction[ameta["geom_id"]][0] = fric
        self.model.geom_priority[ameta["geom_id"]] = 1
        # Scale diagonal inertia roughly with mass & size^2, then call mj_setConst
        r_eff = max(float(np.mean(size[size > 0])), 0.015)
        self.model.body_inertia[ameta["body_id"]] = np.full(3, 0.4 * mass * (r_eff ** 2))
        mujoco.mj_setConst(self.model, self.data)

        # Park all objects AFTER mj_setConst (mj_setConst resets qpos to qpos0)
        for name, cfg in OBJECT_CONFIG.items():
            meta = self._obj_meta[name]
            adr = meta["qpos_adr"]
            self.data.qpos[adr : adr + 3] = cfg["park"]
            self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]

        jitter = 0.008 if self.domain_rand else 0.004
        dx, dy = self.np_random.uniform(-jitter, jitter, size=2)
        sx, sy = -0.002 + float(dx), -0.008 + float(dy)
        yaw = float(self.np_random.uniform(-np.pi, np.pi))
        adr = ameta["qpos_adr"]
        self.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        spawn_z = self._compute_no_penetration_z(ameta["geom_id"], adr, (sx, sy))
        self.data.qpos[adr : adr + 3] = [sx, sy, spawn_z]

        mujoco.mj_forward(self.model, self.data)
        forces, palm_force, _ = contact_summary(self.model, self.data, ameta["geom_id"])
        frame = self._compute_student_frame(forces, palm_force)
        for _ in range(self.history_len):
            self._obs_history.append(frame.copy())
        obs = np.concatenate(list(self._obs_history)).astype(np.float32)
        for _ in range(4):
            self._obs_queue.append(obs.copy())
            self._act_queue.append(self._target_ctrl.copy())

        return obs, {
            "object_type": self._active_obj,
            "grasp_mode": self._active_grasp,
            "tilt_deg": self._target_tilt_deg,
            "break_force": self._break_force,
            "obs_teacher": self.get_teacher_obs(forces, palm_force),
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        if self.use_delta_actions:
            candidate = np.clip(self._target_ctrl + 0.06 * action, self._ctrl_low, self._ctrl_high)
        else:
            candidate = self._ctrl_low + 0.5 * (action + 1.0) * (self._ctrl_high - self._ctrl_low)

        step_rad = np.deg2rad(1.0)
        quantized = np.round(candidate / step_rad) * step_rad
        mask = np.abs(quantized - self._target_ctrl) >= self.deadband_rad
        self._target_ctrl = np.where(mask, quantized, self._target_ctrl)
        self._target_ctrl = np.clip(self._target_ctrl, self._ctrl_low, self._ctrl_high)

        self._act_queue.append(self._target_ctrl.copy())
        applied_ctrl = self._act_queue[-1 - min(self._action_delay, len(self._act_queue) - 1)]
        self.data.ctrl[:] = applied_ctrl

        if not self._instant_tilt and self._target_tilt_deg > 0.0:
            ramp = float(np.clip((self._step_count - 35) / 30.0, 0.0, 1.0))
            self._apply_gravity_tilt(ramp * self._target_tilt_deg, self._target_tilt_az)

        ameta = self._obj_meta[self._active_obj]
        self.data.xfrc_applied[ameta["body_id"], :] = 0.0
        for start, end, force_vec in self._pulse_events:
            if start <= self._step_count < end:
                self.data.xfrc_applied[ameta["body_id"], :3] = force_vec

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        forces, palm_force, touching = contact_summary(self.model, self.data, ameta["geom_id"])
        frame = self._compute_student_frame(forces, palm_force)
        self._obs_history.append(frame)
        stacked = np.concatenate(list(self._obs_history)).astype(np.float32)
        self._obs_queue.append(stacked)
        obs = self._obs_queue[-1 - min(self._obs_delay, len(self._obs_queue) - 1)]

        reward, terminated, info = self._compute_reward_and_info(action, forces, palm_force, touching)
        info["obs_teacher"] = self.get_teacher_obs(forces, palm_force)
        self._prev_action = action.copy()
        truncated = self._step_count >= self.max_episode_steps
        return obs, reward, terminated, truncated, info

    def resample_disturbances(self, rng: np.random.Generator) -> None:
        """Override pulse_events and obs/action delays with fresh random draws."""
        self._pulse_events = []
        p_low, p_high = self.pulse_range
        if p_high > 0.0:
            n_pulses = int(rng.integers(1, 3))
            for _ in range(n_pulses):
                start = int(rng.integers(40, max(45, self.max_episode_steps - 35)))
                mag = float(rng.uniform(p_low, p_high))
                vec = rng.normal(size=3)
                vec /= np.linalg.norm(vec) + 1e-8
                self._pulse_events.append((start, start + 5, mag * vec))
        self._obs_delay = int(rng.integers(0, 3)) if self.domain_rand else 0
        self._action_delay = int(rng.integers(0, 3)) if self.domain_rand else 0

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
