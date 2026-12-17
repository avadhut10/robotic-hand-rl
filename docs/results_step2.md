# Step 2 Results: Object Distribution, Scripted Demos, BC+DAgger & RL Fine-Tuning

Branch: `feat/demos-bc-rl` (from `fix/honest-grasp`)  
Environment: `envs/robotic_hand_env_v2.py` (`6` actuators, `0.06 rad/step` delta-position at `50 Hz`, `ACT_FORCE_LIMIT = 0.40 N·m`, `mj_contactForce >= 0.20 N` for `25` consecutive steps, `broken == False`, `0–135°` tilt ramp + `0.5–2.0 N` pulses, `domain_rand=True`, `force_sensor=True`, `history_len=4`).

---

## 1. Phase A: Procedural Object Distribution & Env Fixes

- **Spawn-z fix + `mj_setConst` park ordering (`A1`, `A2`)**: Fixed `spawn_z` via `mj_geomDistance > 0.001 m` across all hand geoms and parked all inactive object slots *after* `mujoco.mj_setConst()` (because `mj_setConst` resets `qpos` to `qpos0`, which previously left `obj_sphere` at the palm colliding with other families).
- **Procedural families & disjoint split (`configs/object_split.json`)**: `sphere`, `ellipsoid`, `cylinder`, `box`, `flat` with `condim="4"`, mass `25–130 g` (train) vs `131–150 g` (held-out), friction `0.6–1.5` (train) vs `0.5–0.59` (held-out), and fragility `break_force` (`2.5–5.0 N` fragile at `p=0.25` train, `2.0–2.5 N` at `p=0.35` held-out).
- **Force sensor (`A5`) & Teacher/Student obs (`A6`)**: `obs_student` = `180` dims (`45` per frame × `4` steps, with `0.1 N` Gaussian noise, `0.05 N` quantization, 1-step lag); `obs_teacher` = `67` dims (single frame + size, mass, friction, `break_force`, exact digit/palm forces, object pose/vel).
- **Unit tests (`tests/test_env_v2.py` + `tests/test_env_v2_objects.py`)**: **13/13 passed** in `13.82 s`.

---

## 2. Phase B: Reachability Pruning & Closed-Loop Demonstrator

### Static-Config Reachability Check (`scripts/check_reach.py`)
Static-config grid search at `0°` tilt (`results/reach_feasibility.json`) showed that `tripod` (`0–15%`), `pinch` (`0–5%`), and `lateral` (`5%`) are physically infeasible with this 6-actuator hand (`1-DOF` coupled finger flexion without MCP abduction/adduction; palm-up object spawning prevents `palm_force < 0.05 N` for pinch; `thumb_distal` collides with `middle_proximal`/`ring_proximal`). These modes and `flat` (`0%` in `power` due to `5–10 mm` thickness) were pruned from `MODE_OBJECT_COMPAT`, leaving `power` on `("sphere", "ellipsoid", "cylinder", "box")`.

### Closed-Loop Demonstrator (`controllers/reactive_grasp.py`, `scripts/eval_demonstrator.py`)
Evaluated on TRAIN (`domain_rand=True`, `0–135°` tilt, `0.5–2.0 N` pulses, `30` episodes per family):

| Family | Mode | Success | Broken | Drop | Mean Peak Force |
|---|---|---:|---:|---:|---:|
| `sphere` | `power` | 56.7% | 10.0% | 3.3% | 5.79 N |
| `ellipsoid` | `power` | 46.7% | 10.0% | 20.0% | 5.81 N |
| `cylinder` | `power` | 20.0% | 10.0% | 36.7% | 4.24 N |
| `box` | `power` | 53.3% | 13.3% | 13.3% | 6.33 N |

**Honest failure note**: With `ACT_FORCE_LIMIT = 0.40 N·m`, `25%` fragile objects, `0–2` step action/obs delays, `0–135°` tilt, and `0.5–2.0 N` pulses, even an open-loop oracle sweep across 4 strategies reaches only `53–73%` (`sphere 73.3%`, `cylinder 73.3%`, `box 60.0%`, `ellipsoid 53.3%`). `gen_demos.py` filters for **successful, non-broken episodes only**, yielding clean recovery-augmented demonstrations (`1,000` successful episodes out of `2,115` attempted = `47.28%` in `170.81 s` across 4 workers; `177,149` train / `19,771` val transitions).

---

## 3. Phase C: Behaviour Cloning + DAgger (`bc_train.py`)

256×256 LayerNorm MLP trained on `obs_student` (`30` online eval episodes per split):

| Method | Train Success | Train Broken | Held-Out Success | Held-Out Broken |
|---|---:|---:|---:|---:|
| Demonstrator (teacher obs) | 47.3% (overall) | 10.8% | 10.0% | — |
| **BC-only** (15 epochs) | 53.3% | 10.0% | 10.0% | 70.0% |
| **BC+DAgger** (3 rounds, 222k trans.) | **56.7%** | **3.3%** | **20.0%** | 66.7% |

`BC+DAgger` doubled held-out success (`10.0% -> 20.0%`, `2.00×` the demonstrator's `10.0%` held-out rate) and cut TRAIN break rate from `10.0%` to `3.3%`.

---

## 4. Phase D: RL Fine-Tuning Comparison (5 Seeds `42–46`, `5,000` env steps/seed)

Evaluated on `held_out` (`25` episodes per seed, `0–135°` tilt, `0.5–2.0 N` pulses; mean ± 95% CI across 5 seeds) and tilt sweep (`15` episodes per tilt):

| Method | Held-Out Success | Broken Rate | Mean Hold Force | Force Margin | 0° | 45° | 90° | 135° | 180° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D0 `SAC-scratch`** | 4.8 ± 6.3% | 40.8 ± 13.7% | 1.79 N | -0.58 N | 9.3% | 6.7% | 4.0% | 4.0% | 0.0% |
| **D1 `BC+DAgger`** (no RL) | 20.0% | 66.7% | 2.39 N | — | — | — | — | — | — |
| **D2 `BC-init SAC`** (critic warmup + BC reg.) | **20.0 ± 3.5%** | 78.4 ± 4.7% | 6.69 N | -2.46 N | **18.7%** | **18.7%** | **17.3%** | **21.3%** | **16.0%** |
| **D3 `RLPD-style`** (50/50, UTD=2, LN) | 7.2 ± 2.9% | 73.6 ± 7.3% | 2.91 N | -1.83 N | 14.7% | 10.7% | 8.0% | 9.3% | 9.3% |
| **D4 `Residual RL`** (deployable prior) | 7.2 ± 2.9% | 84.0 ± 2.5% | 1.40 N | -2.55 N | 8.0% | 6.7% | 6.7% | 9.3% | 6.7% |

### Key Takeaways & Honest Failures
1. **Critic-only warmup in `D2` preserves the BC prior**: `D2_bc_init_sac` achieves **20.0 ± 3.5%** (`4.2×` higher than `D0_sac_scratch` at `5k` steps) and maintains `16.0–21.3%` across `0°–180°` tilt. By contrast, `D3_rlpd` (without critic warmup) suffered actor degradation from the randomly initialized critic at `5k` steps (`7.2 ± 2.9%`).
2. **Why `held_out` break rate is high (`66.7–84.0%`)**: Held-out objects have `break_force` down to `2.0–2.5 N` (`35%` fragile) and `5.9 N` max, whereas `obs_student` does **not** observe `break_force`, `mass`, or `friction`. Both `BC+DAgger` and `D4`'s deployable prior apply train-calibrated squeeze forces (`~5–6 N`), which exceed the held-out `2.0–2.5 N` fragility threshold.
3. **Close-camera videos (`results/videos_step2/`)**:
   - `heldout_sphere.gif`: `success=True`, `peak_force=5.03 N` (`bf=4.73 N`, triggered overload after 25 hold steps)
   - `heldout_box.gif`: `success=False`, `broken=True`, `peak_force=4.66 N` (`bf=2.19 N`)
   - `flat_slab.gif`: `success=False`, `broken=True`, `peak_force=7.60 N` (`bf=2.19 N`)
   - `palm_down_180.gif`: `success=True`, `broken=False`, `peak_force=5.20 N` (`bf=4.73 N`)
   - `fragile_low_force.gif`: `success=False`, `broken=True`, `peak_force=4.53 N` (`bf=3.00 N`)
