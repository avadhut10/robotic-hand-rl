"""
Scripted baseline test for ALL 4 grasping techniques (power, tripod, pinch, lateral)
on the circular ball to verify each technique is physically achievable in MuJoCo.
"""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"

DIGIT_BODIES = {
    "thumb": ("thumb_proximal", "thumb_middle", "thumb_distal"),
    "index": ("index_proximal", "index_middle", "index_distal"),
    "middle": ("middle_proximal", "middle_middle", "middle_distal"),
    "ring": ("ring_proximal", "ring_middle", "ring_distal"),
    "pinky": ("pinky_proximal", "pinky_middle", "pinky_distal"),
}

# Scripted normalized actuator targets [thumb_abd, thumb_flex, index, middle, ring, pinky]
TECHNIQUE_TARGETS = {
    "power":   np.array([0.75, 0.90, 0.95, 0.95, 0.95, 0.95]),
    "tripod":  np.array([0.85, 0.85, 0.90, 0.90, 0.05, 0.05]),
    "pinch":   np.array([0.70, 0.90, 0.95, 0.05, 0.05, 0.05]),
    "lateral": np.array([0.90, 0.85, 0.90, 0.95, 0.95, 0.95]),
}


def get_digit_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> set[str]:
    obj_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_sphere_geom")
    body_to_digit = {}
    for digit, bodies in DIGIT_BODIES.items():
        for b in bodies:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
            body_to_digit[bid] = digit

    touching: set[str] = set()
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = c.geom1, c.geom2
        other = g2 if g1 == obj_geom_id else (g1 if g2 == obj_geom_id else -1)
        if other != -1:
            bid = int(model.geom_bodyid[other])
            if bid in body_to_digit:
                touching.add(body_to_digit[bid])
    return touching


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    ctrl_low = model.actuator_ctrlrange[:, 0]
    ctrl_high = model.actuator_ctrlrange[:, 1]
    obj_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "obj_sphere_site")

    for mode, target_norm in TECHNIQUE_TARGETS.items():
        mujoco.mj_resetData(model, data)
        for _ in range(50):
            mujoco.mj_step(model, data)
        for step in range(100):
            alpha = min(1.0, (step + 1) / 60.0)
            data.ctrl[:] = ctrl_low + alpha * target_norm * (ctrl_high - ctrl_low)
            for _ in range(10):
                mujoco.mj_step(model, data)
        contacts = get_digit_contacts(model, data)
        obj_z = float(data.site_xpos[obj_site][2])
        print(f"{mode:8s} | contacts={sorted(contacts)} (n={len(contacts)}) | obj_z={obj_z:.4f}")


if __name__ == "__main__":
    main()
