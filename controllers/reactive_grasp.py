"""
Closed-loop reactive grasp controller (Phase B demonstrator & deployable prior).

Uses per-digit state machine (APPROACH -> CONTACT -> SQUEEZE -> HOLD) with
fragility-safe force capping and slip compensation. Outputs delta actions in [-1, 1]^6.
"""

from __future__ import annotations

import numpy as np

from envs.robotic_hand_env_v2 import DIGITS, GRASP_MODES


DEFAULT_CTRL_LOW = np.array([-0.3, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
DEFAULT_CTRL_HIGH = np.array([1.2, 1.57, 1.57, 1.57, 1.57, 1.57], dtype=np.float32)

MODE_ACTIVE_DIGITS: dict[str, tuple[str, ...]] = {
    "power": ("thumb", "index", "middle", "ring", "pinky"),
    "tripod": ("thumb", "index", "middle"),
    "pinch": ("thumb", "index"),
    "lateral": ("thumb", "index"),
}


class ReactiveGraspController:
    """Closed-loop contact-driven grasp controller in delta-action space."""

    def __init__(
        self,
        ctrl_low: np.ndarray | None = None,
        ctrl_high: np.ndarray | None = None,
        delta_scale: float = 0.06,
        deadband_rad: float = 0.015,
        f_touch: float = 0.30,
        use_teacher: bool = True,
        params: dict[str, float] | None = None,
    ) -> None:
        self.ctrl_low = (DEFAULT_CTRL_LOW if ctrl_low is None else np.asarray(ctrl_low, dtype=np.float32)).copy()
        self.ctrl_high = (DEFAULT_CTRL_HIGH if ctrl_high is None else np.asarray(ctrl_high, dtype=np.float32)).copy()
        self.delta_scale = float(delta_scale)
        self.deadband_rad = float(deadband_rad)
        self.f_touch = float(f_touch)
        self.use_teacher = bool(use_teacher)
        self.params = params or {}

        self._step = 0
        self._q_cmd = self.ctrl_low.copy()
        self._q_des = self.ctrl_low.copy()
        self._contacted = np.zeros(5, dtype=bool)

    def reset(self) -> None:
        self._step = 0
        self._q_cmd = self.ctrl_low.copy()
        self._q_des = self.ctrl_low.copy()
        self._contacted[:] = False

    def _simulate_env_cmd_update(self, action: np.ndarray) -> None:
        candidate = np.clip(self._q_cmd + self.delta_scale * action, self.ctrl_low, self.ctrl_high)
        step_rad = np.deg2rad(1.0)
        quantized = np.round(candidate / step_rad) * step_rad
        mask = np.abs(quantized - self._q_cmd) >= self.deadband_rad
        self._q_cmd = np.clip(np.where(mask, quantized, self._q_cmd), self.ctrl_low, self.ctrl_high)

    def act(
        self,
        obs: np.ndarray,
        grasp_mode: str | None = None,
        force_sensor_slice: slice | None = None,
    ) -> np.ndarray:
        """Compute delta action in [-1, 1]^6 from teacher_obs (or deployable student obs)."""
        if grasp_mode is None:
            onehot = obs[12:16]
            grasp_mode = GRASP_MODES[int(np.argmax(onehot))]

        active_digits = MODE_ACTIVE_DIGITS[grasp_mode]

        if self.use_teacher:
            obj_size = obs[-22:-19]
            mass = float(obs[-19])
            fric = float(obs[-18])
            break_force = float(obs[-17])
            exact_forces = obs[-16:-10]  # [thumb, index, middle, ring, pinky, palm]
            digit_forces = exact_forces[:5]
            obj_vel = obs[-3:]
            vel_norm = float(np.linalg.norm(obj_vel))
            is_round = bool(
                (abs(obj_size[0] - obj_size[1]) < 1e-4 and abs(obj_size[1] - obj_size[2]) < 1e-4)
                or obj_size[2] < 1e-5
            )
        else:
            mass = 0.08
            fric = 0.8
            break_force = 12.0
            is_round = True
            if force_sensor_slice is not None:
                digit_forces = obs[force_sensor_slice]
            else:
                digit_forces = np.zeros(5, dtype=np.float32)
            vel_norm = 0.0

        p = self.params
        f_cap_frac = float(p.get("f_cap_frac", 0.48))
        load_gain = float(p.get("load_gain", 3.5))
        slip_gain = float(p.get("slip_gain", 1.5))

        # Per-digit safety cap and total hold force target
        f_cap = max(0.65, break_force * f_cap_frac)
        f_hard = max(0.90, break_force * min(0.85, f_cap_frac + 0.17))
        k_slip = load_gain / max(fric, 0.5)
        f_target_total = max(3.5, mass * 9.81 * min(k_slip, 6.0))
        if vel_norm > 0.035 and self._step > 20:
            f_target_total = max(f_target_total, mass * 9.81 * (load_gain + slip_gain) + slip_gain)
        f_target_total = min(f_target_total, f_cap * max(1, len(active_digits)) * 0.85)

        # Thumb abduction (actuator 0)
        abd_round = float(p.get("abd_round", float(self.ctrl_high[0])))
        abd_box = float(p.get("abd_box", 0.95))
        abd_target = 0.55 if grasp_mode in ("lateral", "pinch") else (abd_round if is_round else abd_box)
        if self._q_des[0] < abd_target:
            self._q_des[0] = min(abd_target, self._q_des[0] + 0.060)
        elif self._q_des[0] > abd_target:
            self._q_des[0] = max(abd_target, self._q_des[0] - 0.060)

        total_active_force = float(sum(digit_forces[i] for i, d in enumerate(DIGITS) if d in active_digits))
        n_contacting = sum(1 for i, d in enumerate(DIGITS) if d in active_digits and digit_forces[i] >= 0.25)
        approach_speed = 0.036 if break_force < 6.0 else float(p.get("approach_speed", 0.060))
        f_lock = min(float(p.get("f_lock", 0.95)), f_cap * 0.70)
        thumb_delay = int(round(p.get("thumb_delay", 3)))
        index_mid_delay = int(round(p.get("index_mid_delay", 12)))
        squeeze_step = float(p.get("squeeze_step", 0.025))

        for d_idx, d_name in enumerate(DIGITS):
            act_idx = d_idx + 1  # thumb_flex=1, index=2, middle=3, ring=4, pinky=5
            if d_name not in active_digits:
                self._q_des[act_idx] = self.ctrl_low[act_idx]
                continue

            f_i = float(digit_forces[d_idx])
            if f_i >= f_lock:
                self._contacted[d_idx] = True

            if d_idx == 0 and self._step < thumb_delay:
                continue
            if d_idx in (1, 2) and self._step < index_mid_delay:
                continue

            if f_i > f_hard:
                self._q_des[act_idx] = max(self.ctrl_low[act_idx], self._q_des[act_idx] - 0.12)
            elif f_i > f_cap:
                self._q_des[act_idx] = max(self.ctrl_low[act_idx], self._q_des[act_idx] - 0.05)
            elif not self._contacted[d_idx] or f_i < f_lock * 0.6:
                self._q_des[act_idx] = min(self.ctrl_high[act_idx], self._q_des[act_idx] + approach_speed)
            else:
                if (total_active_force < f_target_total or (vel_norm > 0.035 and n_contacting >= 2)) and f_i < f_cap * 0.85:
                    self._q_des[act_idx] = min(self.ctrl_high[act_idx], self._q_des[act_idx] + squeeze_step)

        action = np.clip((self._q_des - self._q_cmd) / self.delta_scale, -1.0, 1.0).astype(np.float32)
        self._simulate_env_cmd_update(action)
        self._step += 1
        return action
