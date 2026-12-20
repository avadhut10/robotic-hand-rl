# 11-DoF Hand Design Inputs (Collected — Not Yet Built)

*Note: Per project plan, we do **not** build the 11-DoF model until Step 2 Gate C passes on the college PC and the user approves.*

---

## 1. Mechanical / CAD Source
- **Base design**: V1.0 DexHand (The Robot Studio), local CAD/firmware/control files in `f:\Robotic_hand\` (`dexhand-ble-main`, `DOF`, `matlab_hand_design`, `RoboticHandControl`), converted STL meshes already in `rl_hand_project/assets/`.
- **Current 6-actuator MuJoCo model (`assets/hand.xml`)**:
  - **16 revolute joints**:
    - Thumb (`4`): `thumb_abd [-0.3, 1.2]`, `thumb_mcp [0.0, 1.45]`, `thumb_pip [0.0, 1.45]`, `thumb_dip [0.0, 1.35]`
    - Index (`3`): `index_mcp [0.0, 1.65]`, `index_pip [0.0, 1.45]`, `index_dip [0.0, 1.25]`
    - Middle (`3`): `middle_mcp [0.0, 1.65]`, `middle_pip [0.0, 1.45]`, `middle_dip [0.0, 1.25]`
    - Ring (`3`): `ring_mcp [0.0, 1.65]`, `ring_pip [0.0, 1.45]`, `ring_dip [0.0, 1.25]`
    - Pinky (`3`): `pinky_mcp [0.0, 1.65]`, `pinky_pip [0.0, 1.45]`, `pinky_dip [0.0, 1.25]`
  - **6 current actuators**: `act_thumb_abd [-0.3, 1.2]`, `act_thumb_flex [0.0, 1.6]`, `act_index [0.0, 1.6]`, `act_middle [0.0, 1.6]`, `act_ring [0.0, 1.6]`, `act_pinky [0.0, 1.6]` (with `PIP = 0.95*MCP`, `DIP = 0.85*MCP` tendon coupling).

---

## 2. Feetech SCS0009 Servo Datasheet Specs
- **Operating voltage**: `4.0 – 7.4 V` (rated at `6.0 V`)
- **Peak stall torque**: **`2.3 kg·cm` @ 6.0 V (`0.226 N·m`)** *(vs `0.40 N·m` currently in sim — sim torque must be calibrated down or geared for 11-DoF sim-to-real)*
- **Rated continuous torque**: `0.70 – 0.75 kg·cm` @ 6.0 V (`0.069 – 0.074 N·m`)
- **No-load speed**: `0.1 s / 60°` @ 6.0 V (`~10.47 rad/s`, or `0.209 rad` per `20 ms` 50 Hz control step)
- **Stall / running / idle current**: `1.0 A` / `150 mA` / `6 mA` @ 6.0 V
- **Position sensor**: `10-bit` magnetic encoder (`1024` steps over `300°` -> **`0.293°` = `0.0051 rad`** resolution)
- **Bus & telemetry**: TTL half-duplex serial (`38.4 kbps – 1 Mbps`), feedback for position, speed, load/torque, voltage, temperature, current
- **Dimensions & mass**: `23.2 × 12.1 × 25.25 mm`, `13.2 g` (`20T` spline, `1:416` metal gear)

---

## 3. Candidate 11-DoF Allocation (Pending Mounting Answer)
- Keep `6` base actuators + add `5` DoFs:
  - Option 1 (in-hand dexterity for `pinch` / `tripod` / `lateral`): independent `index_abd`, `middle_abd`, `thumb_pip`, `index_pip`, `middle_pip` (uncoupling PIP on thumb/index/middle + abduction on index/middle so fingertips can actually meet for precision pinch/tripod).
  - Option 2 (if wrist/table-pick is in scope): include wrist pitch/roll DoFs.

## 4. Open Question for User
- **How is the hand mounted?** (Fixed palm-up on a bench, or mounted on a wrist/arm to reach down and pick objects off a table?)
