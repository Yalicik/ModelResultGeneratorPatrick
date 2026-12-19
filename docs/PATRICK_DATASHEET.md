# Patrick arm: torque and angle tuning datasheet

Written 2026-12-19 from `~/Desktop/PatrickMovementControllers` (files dated 2026-12-14).

**Read this first.** The values come from three places, and they are not equally trustworthy:

| Part | Source | How far to trust it |
|---|---|---|
| A. Angle tuning | `~/Desktop/PatrickMovementControllers/patrick_control/config.py` and `arm.py` | Exact for the Desktop copy. The robot's own copy has different Joint3 values (part C). |
| B. Torque tuning | Arm firmware, `~/ee451_ws/patrick_new_ws/firmware/patrick_arm_bridge/` (dated 2026-12-14) | The Desktop folder holds **no torque numbers**; they are all in the firmware. This PC copy is older than what is flashed on the robot (it has a ±25° shoulder window, the controller expects ±90°). |
| C. Differences on the robot | Copy of the robot's `config.py` taken 2026-12-16 (`configs/robot_snapshots/`) | Three days old. The robot computer was not reachable today, so nothing here was re-read from it. |

Joint order everywhere: `Joint1, Joint2, Joint3, Joint4, Joint5R, Joint5L`. The controller works in radians; degrees are added here for reading.

---

## A. Angle tuning (Desktop folder)

### A1. Joints, limits and home

| # | Joint | Actuator | What it moves | Lower limit | Upper limit | Home |
|---|---|---|---|---|---|---|
| 0 | Joint1 | Stepper, no encoder | Arm base turn | 0.785 rad (45.00°) | 0.785 rad (45.00°) | 0.785 rad (45.00°) |
| 1 | Joint2 | 24 V DC worm motor + AS5048A encoder | Shoulder | −1.48 rad (−84.80°) | +1.48 rad (+84.80°) | 0 (upper arm vertical) |
| 2 | Joint3 | Dynamixel RX-64, ID 1 | Sideways swing of the arm | 1.53 rad (87.66°) | 3.28 rad (187.93°) | 1.571 rad (90.00°) |
| 3 | Joint4 | Dynamixel RX-64, ID 2 | Forearm lift | 0.16 rad (9.17°) | 3.89 rad (222.88°) | 0 → held at 0.16 rad (9.17°) by the limit |
| 4 | Joint5R | Dynamixel AX-18, ID 4 | Right finger | −0.93 rad (−53.29°), open | −0.30 rad (−17.19°), closed | −0.90 rad (−51.57°) |
| 5 | Joint5L | Dynamixel AX-18, ID 5 | Left finger | +0.30 rad (+17.19°), closed | +0.93 rad (+53.29°), open | +0.90 rad (+51.57°) |

Notes:

- "What it moves" for Joint3 and Joint4 follows your description of 2026-12-16. The folder's README calls them "elbow" and "wrist pitch".
- Joint1 is pinned: both limits are 45°, so any other target is ignored.
- Joint3 and Joint4 limits are marked **provisional** in `config.py`. Its comments give them as raw servo angles 10 … ~110° (Joint3) and 10 … ~224° (Joint4).
- Joint2 limit is 5° inside the firmware's ±90° window.
- Limits were measured on 2026-12-14 with about 3° margin. Finger limits are noted as verified 2026-06-11.
- The hand-roll wrist (servo ID 3) is not in this folder at all.

Source: `config.py` lines 19–41.

### A2. Speed limits per joint

| Joint | Max speed | In degrees | Largest step per command |
|---|---|---|---|
| Joint1 | 0 | 0 | 0 (never moves) |
| Joint2 | 0.12 rad/s | 6.88°/s | 0.69° |
| Joint3 | 0.6 rad/s | 34.38°/s | 3.44° |
| Joint4 | 0.8 rad/s | 45.84°/s | 4.58° |
| Joint5R, Joint5L | 1.5 rad/s | 85.94°/s | 8.59° |

"Largest step" is the speed limit times 0.1 s, the longest time gap `command()` counts between two commands.

Source: `config.py` line 45, `arm.py` lines 157–179.

### A3. How a target angle is treated

| Rule | Value |
|---|---|
| Target outside a limit | Clamped to the limit, never rejected |
| Target far from the last goal | Approached at the joint's max speed; it never jumps |
| Target is NaN or missing | Joint keeps its last goal |
| Servo did not answer at start | Joint is frozen for the whole run |
| Command rate the firmware is tuned for | 25 Hz |
| `move_to()` motion shape | S-curve (cosine), 25 steps per second |
| `move_to()` duration when not given | Longest of 1.0 s and (π/2 × distance ÷ max speed) over all joints |
| `move_to()` extra settling time | Up to 5 s, until every goal is within 0.0001 rad |

Source: `arm.py` lines 153–211.

---

## B. Torque tuning

### B1. What the Desktop folder itself does with torque

The Python code only switches torque on and off and reads the finger load. It never sets a torque limit or a gain.

| Item | Behaviour |
|---|---|
| Torque on (`E`, `enable()`) | Every joint holds where it is. Goals restart from the measured pose. |
| Servos that must answer before torque on | IDs 1 and 2. If one is silent, `enable()` refuses to start. |
| Wait after sending `E` | 2.0 s |
| Torque off (`D`, `disable()`) | Servos go limp, stepper is free, the worm-gear shoulder still holds. |
| End of a `deploy.py` run | Torque stays on. `--release` switches it off. |
| Finger load reading | `gripper_load`, two values from −1 to 1. Size = fraction of the servo's stall torque. |
| Shoulder faults reported | `ERR J2 stall`, `ERR J2 limit`, `ERR J2 encoder`. The motor stays off until the next enable. |

Source: `arm.py` lines 105–150, `config.py` lines 49–60, `README.md` sections 3 and 7.

### B2. Finger grip torque (firmware, AX-18 IDs 4 and 5)

The fingers close until a torque level is reached, then hold at the contact point.

| Setting | Value | Meaning |
|---|---|---|
| Torque limit | 30 % of stall (register value 306 of 1023) | Hard cap on grip force. Written again at every enable. |
| Grip load target | 20 % of stall | When the measured load passes this while closing, the finger stops and holds. |
| Extra squeeze after contact | 2.0° of servo angle | Hold point = contact angle + this. |
| "Closing" threshold | Goal more than 1.0° past the present angle | Only then does the hold engage. |
| Release threshold | Goal more than 1.0° toward open | Frees the hold. |
| Load check period | 50 ms, both fingers each time | |
| Overload recovery check | One finger every 1000 ms, alternating | Restores the torque limit if the servo shut itself down. |

For scale: with the AX-18A's rated stall torque of 1.8 N·m, 30 % is about 0.54 N·m and 20 % about 0.36 N·m. The servo's load reading is a rough estimate, not a measured torque.

Source: `patrick_arm_bridge.ino` lines 154–180, 271–280, 383–458.

### B3. Joint3 and Joint4 servos (firmware, RX-64 IDs 1 and 2)

| Setting | Value |
|---|---|
| Torque limit | **None set by the firmware.** They run at whatever limit is stored in the servo. |
| Speed at enable / after recovery | 10 rpm (60°/s) |
| Speed floor while following goals | 2 rpm (12°/s) |
| Speed ceiling | 25 rpm (150°/s) |
| Speed lead | 1.3 × the speed the incoming goals imply |
| Smallest goal change sent to the servo | 0.10° |
| Raw servo angle clamp | 10° … 350° |

The same speed settings apply to the finger servos.

Source: `patrick_arm_bridge.ino` lines 132–147, 248–262, 360–376.

### B4. Shoulder DC motor (firmware, Joint2)

| Setting | Value | Meaning |
|---|---|---|
| Max motor drive | PWM 64 of 255 (25 %) | This is the shoulder's torque cap. |
| Min motor drive | PWM 10 | Added to overcome sticking. |
| Kp | 12 PWM per degree | |
| Ki | 4 PWM per degree·second | |
| Kd | 0.1 PWM per degree/second | Acts on the filtered measurement. |
| Speed feed-forward | 3.6 PWM per degree/second | |
| Max speed | 8°/s (0.14 rad/s) | The controller's own cap is lower: 6.88°/s. |
| Max acceleration | 16°/s² | |
| Stop band | 0.08° | Inside this the motor switches off and the worm gear holds. |
| Restart band | 1.0° | Error must exceed this before the motor drives again. |
| Smallest goal change accepted while holding | 0.05° | |
| Control period | 1 ms | |
| Stall fault | Full drive for 500 ms with under 0.3° of motion | Motor off until the next enable. |
| Encoder fault | 3 failed readings in a row | Motor off until the next enable. |
| Limit fault | 5° past the angle window | Motor off until the next enable. |
| Angle window in this firmware copy | Encoder −23° … +27° = Joint2 about −25° … +25° | **Does not match** the ±90° the Desktop controller expects. |
| Zero | Encoder 2.00° = upper arm vertical (set 2026-12-14) | Joint2 = −(encoder − 2.00°) |

Source: `shoulder_dc.h` lines 36–69, 222–311.

### B5. Servo angle maps stored in the firmware

Servo angle = offset + scale × joint angle (degrees). Values stored on the robot with the `C` command replace these defaults.

| Joint | Default offset | Default scale | Status in this copy |
|---|---|---|---|
| Joint3 | 90.0° | 1.0 | Placeholder until calibrated on the robot |
| Joint4 | 55.0° | 1.0 | Placeholder until calibrated on the robot |
| Joint5R | 142.0° | −1.9036 | Fitted to the simulated open/closed poses |
| Joint5L | 248.2° | −1.9036 | Fitted to the simulated open/closed poses |

Source: `patrick_arm_bridge.ino` lines 83–97.

---

## C. Where the robot differs from the Desktop copy

From the robot's `config.py` as copied on 2026-12-16. Everything not listed was identical.

| Item | Desktop copy | Robot copy (2026-12-16) |
|---|---|---|
| Joint3 controller angle | No offset defined | Raw servo angle + 77.5° |
| Joint3 limits | 1.53 … 3.28 rad (87.66° … 187.93°) | Raw 15° … 190° = 92.5° … 267.5° controller (1.614 … 4.669 rad) |
| Joint3 home | 1.571 rad (90.00°) | 5.1943 rad (297.61°, raw 220.11°). This is outside the robot copy's own upper limit, so it would be held at 267.5°. |

Still open:

- The Joint3 home value and the Joint3 limit on the robot do not agree with each other. This was not settled on 2026-12-16.
- Which firmware is flashed on the robot is not known from the PC. The values in part B need checking against the robot's own firmware source before they are relied on.
- The servo angle maps actually stored on the robot (part B5) can only be read from the robot.
