# Step 2 Results: Object Distribution, Scripted Demos, BC+DAgger & RL Fine-Tuning

Branch: `feat/demos-bc-rl` (from `fix/honest-grasp`)  
Environment: `envs/robotic_hand_env_v2.py` (`6` actuators, `0.06 rad/step` delta-position at `50 Hz`, `ACT_FORCE_LIMIT = 0.40 N·m`, `mj_contactForce >= 0.20 N` for `25` consecutive steps, `broken == False`, `0–135°` tilt ramp + `0.5–2.0 N` pulses, `domain_rand=True`, `force_sensor=True`, `history_len=4`).

---

## 1. Phase A: Procedural Object Distribution & Env Fixes

- **Spawn-z fix + `mj_setConst` park ordering (`A1`, `A2`)**: Fixed `spawn_z` via `mj_geomDistance > 0.001 m` across all hand geoms and parked all inactive object slots *after* `mujoco.mj_setConst()` (because `mj_setConst` resets `qpos` to `qpos0`, which previously left `obj_sphere` at the palm colliding with other families).
- **Procedural families & disjoint split (`configs/object_split.json`)**: `sphere`, `ellipsoid`, `cylinder`, `box`, `flat` with `condim="4"`, mass `25–130 g` (train) vs `131–150 g` (held-out), friction `0.6–1.5` (train) vs `0.5–0.59` (held-out), and fragility `break_force` (`2.5–5.0 N` fragile at `p=0.25` train, `2.0–2.5 N` at `p=0.35` held-out).
- **Force sensor (`A5`) & Teacher/Student obs (`A6`)**: `obs_student` = `180` dims (`45` per frame × `4` steps, with `0.1 N` Gaussian noise, `0.05 N` quantization, 1-step lag); `obs_teacher` = `67` dims (single frame + size, mass, friction, `break_force`, exact digit/palm forces, object pose/vel).
- **Unit tests (`tests/test_env_v2.py` + `tests/test_env_v2_objects.py`)**: **13/13 passed**.

---

## 2. Phase B: Reachability Pruning & Closed-Loop Demonstrator

### Static-Config Reachability Check (`scripts/check_reach.py`)
Static-config grid search at `0°` tilt (`results/reach_feasibility.json`) showed `tripod` (`0–15%`), `pinch` (`0–5%`), `lateral` (`5%`), and `flat` (`0%` in `power`) are physically infeasible with this 6-actuator hand (`1-DOF` coupled finger flexion without MCP abduction/adduction; palm-up object spawning prevents `palm_force < 0.05 N` for pinch; `thumb_distal` collides with `middle_proximal`/`ring_proximal`). These modes and `flat` were pruned from `MODE_OBJECT_COMPAT`, leaving `power` on `("sphere", "ellipsoid", "cylinder", "box")`.

### Closed-Loop Demonstrator (`controllers/reactive_grasp.py`, `scripts/eval_demonstrator.py`)
Evaluated on TRAIN (`domain_rand=True`, `0–135°` tilt, `0.5–2.0 N` pulses, `30` episodes per family):

| Family | Mode | Success | Broken | Drop | Mean Peak Force |
|---|---|---:|---:|---:|---:|
| `sphere` | `power` | 56.7% | 10.0% | 3.3% | 5.79 N |
| `ellipsoid` | `power` | 46.7% | 10.0% | 20.0% | 5.81 N |
| `cylinder` | `power` | 20.0% | 10.0% | 36.7% | 4.24 N |
| `box` | `power` | 53.3% | 13.3% | 13.3% | 6.33 N |

**20k Demo Collection (`scripts/gen_demos.py`, 8 workers)**: Collected **`20,000` successful non-broken episodes** out of `42,747` attempted (`46.79%` success rate, `544.63 s`), with `0.05` action-noise injection and clean corrective labels (`data/demos/manifest.json`).

---

## 3. Phase C: Behaviour Cloning + DAgger (`bc_train.py`, 50 eval episodes)

| Method | Train Success | Train Broken | Held-Out Success | Held-Out Broken |
|---|---:|---:|---:|---:|
| Demonstrator (teacher obs) | 46.8% (overall) | — | 12.0% | 60.0% |
| **BC-only** (25 epochs) | 54.0% | 12.0% | 8.0% | 78.0% |
| **BC+DAgger** (5 rounds) | 54.0% | 12.0% | 8.0% | 78.0% |

---

## 4. Phase D: Full-Scale RL Comparison (5 Seeds `42–46`, `200,000` env steps/seed)

Evaluated on `held_out` (`25` episodes per seed, `0–135°` tilt, `0.5–2.0 N` pulses; mean ± 95% CI across 5 seeds) and tilt sweep (`15` episodes per tilt):

| Method | Final Held-Out | Peak Curve | Broken Rate | Drop Rate | Mean Hold Force | Force Margin | 0° | 45° | 90° | 135° | 180° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D0 `SAC-scratch`** | **8.8 ± 3.8%** | 26.7% | 60.0 ± 7.8% | 36.8% | 3.37 N | -1.51 N | 17.3% | 18.7% | 16.0% | 12.0% | 4.0% |
| **D1 `BC+DAgger`** (no RL) | 8.0% | — | 78.0% | 12.0% | 3.07 N | — | — | — | — | — | — |
| **D2 `BC-init SAC`** | 6.4 ± 4.0% | 26.7% | 82.4 ± 7.7% | 16.8% | 4.92 N | -2.65 N | 10.7% | 12.0% | 9.3% | 8.0% | **9.3%** |
| **D3 `RLPD-style`** | **8.8 ± 6.3%** | **40.0%** | 74.4 ± 5.9% | 23.2% | 2.18 N | -2.19 N | 14.7% | 14.7% | 9.3% | 12.0% | 4.0% |
| **D4 `Residual RL`** | 4.0 ± 0.0% | 20.0% | 85.6 ± 3.1% | 14.4% | 2.19 N | -3.29 N | 0.0% | 0.0% | 0.0% | 1.3% | 0.0% |

### Key Takeaways & Honest Diagnosis
1. **Why `held_out` breakage (`60–85.6%`) dominates over `200k` steps**: On `held_out`, objects are heavier (`131–150 g`), lower-friction (`0.50–0.59`), and much more fragile (`break_force = 2.0–5.9 N`, `35%` at `2.0–2.5 N`) than `train` (`2.5–20.0 N`), while `obs_student` does **not** observe `break_force`. Even the privileged `teacher` demonstrator gets only `12.0%` (`60%` broken) on `held_out`. Over `200k` steps on `train`, RL learns to squeeze harder (`~5 N`) to survive `135°` tilt + `2 N` pulses on `train` objects, which raises `held_out` breakage (`D3` peaked at **40.0%** mid-training before rising squeeze forces pushed breakage to `74.4%`).
2. **Sample efficiency**: `D3_rlpd` reached the highest mid-training peak (`40.0%` held-out), and `D2`/`D3`/`D4` cut drop rates to `14.4–23.2%` (vs `36.8%` for `D0_sac_scratch`).
3. **Close-camera videos (`results/videos_step2/`)**: Updated from the college PC `200k`-step `D2_bc_init_sac_s42` checkpoint (`heldout_sphere.gif`, `heldout_box.gif`, `flat_slab.gif`, `palm_down_180.gif`, `fragile_low_force.gif`).
