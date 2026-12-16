"""
Check kinematic reachability of all 5 fingertip pads to the 48 mm ball (r=0.024m)
using MuJoCo mj_geomDistance, plus thumb-tip to index-tip minimum distance.
"""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
PADS = ("thumb_pad", "index_pad", "middle_pad", "ring_pad", "pinky_pad")


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)

    obj_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_sphere_geom")
    pad_ids = {p: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p) for p in PADS}
    thumb_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "thumb_tip")
    index_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "index_tip")

    ctrl_low = model.actuator_ctrlrange[:, 0]
    ctrl_high = model.actuator_ctrlrange[:, 1]

    min_gaps = {p: np.inf for p in PADS}
    min_thumb_index = np.inf

    # Sweep curl from 0.0 to 1.0 across thumb_abd values
    for abd in np.linspace(0.0, 1.0, 6):
        for curl in np.linspace(0.0, 1.0, 21):
            mujoco.mj_resetData(model, data)
            data.qpos[0] = ctrl_low[0] + abd * (ctrl_high[0] - ctrl_low[0])
            for j_idx, act_idx in [(1, 1), (4, 2), (7, 3), (10, 4), (13, 5)]:
                ang = ctrl_low[act_idx] + curl * (ctrl_high[act_idx] - ctrl_low[act_idx])
                data.qpos[j_idx] = ang
                data.qpos[j_idx + 1] = 0.95 * ang
                data.qpos[j_idx + 2] = 0.85 * ang
            mujoco.mj_forward(model, data)

            for p, gid in pad_ids.items():
                d = mujoco.mj_geomDistance(model, data, gid, obj_geom_id, 0.2, None)
                if d < min_gaps[p]:
                    min_gaps[p] = d

            ti_dist = float(np.linalg.norm(data.site_xpos[thumb_site] - data.site_xpos[index_site]))
            if ti_dist < min_thumb_index:
                min_thumb_index = ti_dist

    print("=== Minimum Surface Gap to 48mm Ball (mm) ===")
    for p, g in min_gaps.items():
        print(f"  {p:12s}: {g * 1000:+6.2f} mm")
    print(f"Min thumb_tip <-> index_tip distance: {min_thumb_index * 1000:.2f} mm")


if __name__ == "__main__":
    main()
