# Sim-to-Real Gaps & Deployment Notes

1. **Tendon Backlash & Compliance:** MuJoCo models finger joint coupling via rigid `<equality><joint>` constraints (`0.95` / `0.85`). Physical bicycle-spoke tendons and rubber-band return springs introduce hysteresis, slack, and elastic compliance.
2. **Servo Speed & Torque Limits:** Physical `SCS0009` / `E-max` micro-servos have finite slew (~200 ms / 60°) and stall torque (`~0.15–0.23 N·m`). `RoboticHandEnvV2` approximates this with `ACT_FORCE_LIMIT = 0.40 N·m`, `0.06 rad` delta actions at `50 Hz`, 1° quantization, and `JOINT_DEADBAND = 0.015 rad`.
3. **Lack of Tactile Sensing:** The physical hand has no force sensors. Policies trained with `--privileged-contacts` serve as an upper-bound oracle ablation; deployable policies use only joint positions, previous actions, and vision-estimated object pose/velocity.
4. **Vision / Serial Latency:** Physical MediaPipe + `pyFirmata` + Arduino `Servo.h` adds ~93 ms software latency; `domain_rand=True` injects 0–2 control steps (0–40 ms) of observation/action delay.
5. **Hardware Validation:** Physical hardware validation is future work once the hardware platform is re-assembled.
