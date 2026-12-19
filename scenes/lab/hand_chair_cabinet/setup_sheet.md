# Set-up sheet: hand_chair_cabinet

Scene `78d31125b9`. Frame: origin **O** = Kobuki centre at the start (midpoint between the drive wheels), **+x** = the direction the ZED 2 looks ("along the line"), **+y** = 90° to its left. Metres.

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
| **B** | bottle centre | +1.880 | -0.090 | +1.704 | 1.882 |
| **T1** | table corner, near left | +1.800 | +0.310 |  | 1.826 |
| **T2** | table corner, near right | +1.800 | -0.490 |  | 1.866 |
| **T3** | table corner, far left | +2.400 | +0.310 |  | 2.420 |
| **T4** | table corner, far right | +2.400 | -0.490 |  | 2.450 |
| **K1** | obstacle 1 centre (chair, turned +30.0 deg, w 0.43, seat 0.44, back 0.85) | +0.500 | +0.660 |  | 0.828 |
| **K1a** | obstacle 1, footprint corner nearest the robot | +0.421 | +0.366 |  | 0.558 |
| **K1b** | obstacle 1, footprint corner nearest the robot | +0.206 | +0.739 |  | 0.767 |
| **K2** | obstacle 2 centre (cabinet, turned +0.0 deg, w 0.51, d 0.30, h 1.40) | +0.690 | -0.990 |  | 1.207 |
| **K2a** | obstacle 2, footprint corner nearest the robot | +0.435 | -0.840 |  | 0.946 |
| **K2b** | obstacle 2, footprint corner nearest the robot | +0.435 | -1.140 |  | 1.220 |

\* for points close to the line: the along distance measured from the Kobuki's rim on the camera side (the rim is 0.176 m in front of the centre).

## Cross-check distances (straight tape, point to point)

| from | to | metres |
|---|---|---:|
| O | B | 1.882 |
| T1 | B | 0.408 |
| T2 | B | 0.408 |
| O | T1 | 1.826 |
| O | T2 | 1.866 |
| O | T3 | 2.420 |
| O | T4 | 2.450 |

## Accuracy

Simulation (docs/REAL_TEACHER_TEST.md): 0.5 cm of bottle error or 0.5 deg of robot heading error was harmless; 1.5 deg of heading (~3 cm sideways at the bottle) or 1.5 cm of start error cost a quarter of the grasps, and a missed grasp often knocks the bottle over.

## Walls

x from -1.45 to +3.60, y from -2.59 to +2.26 (robot frame).
