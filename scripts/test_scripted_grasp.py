"""
Scripted baseline test: ramp fingers smoothly from open (0) to closed (1)
and check real MuJoCo contacts (mj_contact) between digits and obj_sphere_geom.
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
    obj_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "object_center")
    if obj_site == -1:
        obj_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "obj_sphere_site")

    # Brief 50-step settle, then ramp close over 60 control steps (each 10 sim steps = 20ms)
    for _ in range(50):
        mujoco.mj_step(model, data)

    # Ramp close over 60 control steps (each 10 sim steps = 20ms)
    target_norm = np.array([0.75, 0.90, 0.95, 0.95, 0.95, 0.95])
    for step in range(100):
        alpha = min(1.0, (step + 1) / 60.0)
        ctrl = ctrl_low + alpha * target_norm * (ctrl_high - ctrl_low)
        data.ctrl[:] = ctrl
        for _ in range(10):
            mujoco.mj_step(model, data)

    contacts = get_digit_contacts(model, data)
    obj_z = float(data.site_xpos[obj_site][2])
    print(f"After ramped close: contacting_digits={sorted(contacts)} (count={len(contacts)}), obj_z={obj_z:.4f}")

    # Tilt gravity 17 degrees to test real grip stability
    angle = np.deg2rad(17.0)
    model.opt.gravity[:] = [9.81 * np.sin(angle), 0.0, -9.81 * np.cos(angle)]
    for _ in range(500):
        mujoco.mj_step(model, data)

    contacts_tilt = get_digit_contacts(model, data)
    obj_z_tilt = float(data.site_xpos[obj_site][2])
    print(f"After 17-deg tilt : contacting_digits={sorted(contacts_tilt)} (count={len(contacts_tilt)}), obj_z={obj_z_tilt:.4f}")


if __name__ == "__main__":
    main()
