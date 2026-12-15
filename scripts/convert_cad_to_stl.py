"""
Convert Fusion 360 CAD files (.step and .stl) into scaled (meters) binary .stl meshes
for MuJoCo simulation, and save bounding-box metadata to mesh_metadata.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import trimesh

SOURCE_DIR = Path(r"F:\Robotic_hand\matlab_hand_design\Fusion_files")
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "assets" / "meshes"

# Fusion 360 exports are in millimeters; MuJoCo uses meters.
MM_TO_M = 0.001

PART_MAP = {
    "Base v1.stl": "palm_base.stl",
    "T0_1.step": "T0_1.stl",
    "T0_2.step": "T0_2.stl",
    "T0_3.step": "T0_3.stl",
    "T1_0.step": "T1_0.stl",
    "T1_1.step": "T1_1.stl",
    "T1_2.step": "T1_2.stl",
    "T2_0.step": "T2_0.stl",
    "T2_1.step": "T2_1.stl",
    "T2_2.step": "T2_2.stl",
    "T3_0.step": "T3_0.stl",
    "T3_1.step": "T3_1.stl",
    "T3_2.step": "T3_2.stl",
    "T4_0.step": "T4_0.stl",
    "T4_1.step": "T4_1.stl",
    "T4_2.step": "T4_2.stl",
}


def load_as_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No mesh geometry found in {path}")
        return trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Unsupported geometry type {type(loaded)} for {path}")
    return loaded


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, dict] = {}

    for src_name, dst_name in PART_MAP.items():
        src_path = SOURCE_DIR / src_name
        if not src_path.exists():
            print(f"[SKIP] Missing source: {src_path}")
            continue

        mesh = load_as_mesh(src_path)
        # Fusion 360 .stl exports are in millimeters; cascadio loads .step files in meters.
        if src_path.suffix.lower() == ".stl":
            mesh.apply_scale(MM_TO_M)

        dst_path = OUT_DIR / dst_name
        mesh.export(dst_path, file_type="stl")

        bounds = mesh.bounds.tolist()
        extents = mesh.extents.tolist()
        centroid = mesh.centroid.tolist()

        metadata[dst_name] = {
            "source": src_name,
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "bounds_min_m": [round(v, 5) for v in bounds[0]],
            "bounds_max_m": [round(v, 5) for v in bounds[1]],
            "extents_m": [round(v, 5) for v in extents],
            "centroid_m": [round(v, 5) for v in centroid],
        }
        print(
            f"[OK] {src_name:12s} -> {dst_name:14s} | "
            f"faces={len(mesh.faces):6d} | "
            f"size(mm)={[round(x * 1000, 1) for x in extents]}"
        )

    meta_path = OUT_DIR / "mesh_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved {len(metadata)} meshes and metadata to {OUT_DIR}")


if __name__ == "__main__":
    main()
