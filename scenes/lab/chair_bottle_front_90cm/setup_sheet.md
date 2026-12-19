# Set-up sheet: chair_bottle_front_90cm

Scene `7d306ae69d`. Frame: origin **O** = Kobuki centre at the start (midpoint between the drive wheels), **+x** = the direction the ZED 2 looks ("along the line"), **+y** = 90° to its left. Metres.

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
| **B** | bottle centre | +0.900 | +0.000 | +0.724 | 0.900 |
| **T1** | table corner, near left | +0.800 | +0.225 | +0.624 | 0.831 |
| **T2** | table corner, near right | +0.800 | -0.225 | +0.624 | 0.831 |
| **T3** | table corner, far left | +1.250 | +0.225 | +1.074 | 1.270 |
| **T4** | table corner, far right | +1.250 | -0.225 | +1.074 | 1.270 |

\* for points close to the line: the along distance measured from the Kobuki's rim on the camera side (the rim is 0.176 m in front of the centre).

## Cross-check distances (straight tape, point to point)

| from | to | metres |
|---|---|---:|
| O | B | 0.900 |
| T1 | B | 0.246 |
| T2 | B | 0.246 |
| O | T1 | 0.831 |
| O | T2 | 0.831 |
| O | T3 | 1.270 |
| O | T4 | 1.270 |

## Accuracy

Simulation (docs/REAL_TEACHER_TEST.md): 0.5 cm of bottle error or 0.5 deg of robot heading error was harmless; 1.5 deg of heading (~3 cm sideways at the bottle) or 1.5 cm of start error cost a quarter of the grasps, and a missed grasp often knocks the bottle over.
