# Robotic Hand RL Project (`rl_hand_project`)

Organized workspace for training the 6-DOF anthropomorphic robotic hand (2-DOF thumb + 4 × 1-DOF fingers) in MuJoCo using Reinforcement Learning.

## Folder Structure
- `assets/meshes/` — Converted & scaled (meters) `.stl` meshes from `F:\Robotic_hand\matlab_hand_design\Fusion_files`
- `assets/` — MuJoCo model files (`hand.xml`, `scene.xml`)
- `envs/` — Custom `gymnasium.Env` wrappers (`robotic_hand_env.py`)
- `scripts/` — Utility scripts (CAD-to-STL conversion, mesh inspection, etc.)
- `logs/` — TensorBoard training logs
- `models/` — Saved RL policy checkpoints (`.zip`) and `VecNormalize` stats
- `results/` — Evaluation metrics, learning curve plots, and rendered videos
- `.venv/` — Isolated Python 3.11 virtual environment

## Quick Commands
Activate environment:
```powershell
cd "f:\reinforcemnet learing\rl_hand_project"
.\.venv\Scripts\Activate.ps1
```
Update checklist automatically:
```powershell
python "f:\reinforcemnet learing\check_progress.py"
```
