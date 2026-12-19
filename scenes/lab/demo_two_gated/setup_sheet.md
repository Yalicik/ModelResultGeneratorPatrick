# Set-up sheet: demo_two_gated

Scene `ec79b314a4`. Frame: origin **O** = Kobuki centre at the start (midpoint between the drive wheels), **+x** = the direction the ZED 2 looks ("along the line"), **+y** = 90° to its left. Metres.

## Procedure

1. Without the robot: tape a cross at **O** and a straight line (tape, string or laser) from **O** along +x, past the farthest point below.
2. Place each point: walk its *along* distance on the line, then measure *to the left* (negative = right) at 90° with a set square. Put the bottle last.
3. Check the bottle with the cross-check distances (a second tape measurement from another point). Correct it until all agree within 0.5 cm.
4. Put the robot on **O**: the Kobuki rim (0.176 m radius) touches marks at (±0.176, 0) and (0, ±0.176). Turn it until the camera looks exactly along the line (0.5° = 0.9 cm sideways at 1 m: sight along the arm mount / camera centre to the far end of the line).
5. Remove the line if it could be caught by the wheels; keep the marks.

## Points

| id | what | along x | left y | along x from the rim* | straight from O |
|---|---|---:|---:|---:|---:|
| **O** | Kobuki centre at the start (tape cross) | +0.000 | +0.000 |  | 0.000 |
| **B** | bottle centre | +2.580 | +0.000 | +2.404 | 2.580 |
| **T1** | table corner, near left | +2.500 | +0.400 |  | 2.532 |
| **T2** | table corner, near right | +2.500 | -0.400 |  | 2.532 |
| **T3** | table corner, far left | +3.100 | +0.400 |  | 3.126 |
| **T4** | table corner, far right | +3.100 | -0.400 |  | 3.126 |
| **K1** | obstacle 1 centre (chair, turned +0.0 deg, w 0.43, seat 0.44, back 0.85) | +0.830 | +0.550 |  | 0.996 |
| **K1a** | obstacle 1, footprint corner nearest the robot | +0.615 | +0.335 |  | 0.700 |
| **K1b** | obstacle 1, footprint corner nearest the robot | +0.615 | +0.765 |  | 0.982 |
| **K2** | obstacle 2 centre (cabinet, turned +0.0 deg, w 0.70, d 0.40, h 1.40) | +2.060 | -1.020 |  | 2.299 |
| **K2a** | obstacle 2, footprint corner nearest the robot | +1.710 | -0.820 |  | 1.896 |
| **K2b** | obstacle 2, footprint corner nearest the robot | +1.710 | -1.220 |  | 2.101 |

\* for points close to the line: the along distance measured from the Kobuki's rim on the camera side (the rim is 0.176 m in front of the centre).

## Cross-check distances (straight tape, point to point)

| from | to | metres |
|---|---|---:|
| O | B | 2.580 |
| T1 | B | 0.408 |
| T2 | B | 0.408 |
| O | T1 | 2.532 |
| O | T2 | 2.532 |
| O | T3 | 3.126 |
| O | T4 | 3.126 |

## Accuracy

Simulation (docs/REAL_TEACHER_TEST.md): 0.5 cm of bottle error or 0.5 deg of robot heading error was harmless; 1.5 deg of heading (~3 cm sideways at the bottle) or 1.5 cm of start error cost a quarter of the grasps, and a missed grasp often knocks the bottle over.
