# Set-up sheet: ho_dense_seed176490698

Scene `5ab4ce0580`. Frame: origin **O** = Kobuki centre at the start (midpoint between the drive wheels), **+x** = the direction the ZED 2 looks ("along the line"), **+y** = 90° to its left. Metres.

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
| **B** | bottle centre | +2.261 | +1.111 |  | 2.519 |
| **TC** | table centre (round, diameter 0.81 m) | +2.140 | +0.784 |  | 2.279 |
| **TE** | table edge, nearest on the line origin -> table centre | +1.759 | +0.645 |  | 1.874 |
| **K1** | obstacle 1 centre (chair, turned -45.8 deg, w 0.39, seat 0.44, back 0.79) | +0.971 | -0.516 |  | 1.099 |
| **K1a** | obstacle 1, footprint corner nearest the robot | +0.693 | -0.512 |  | 0.862 |
| **K1b** | obstacle 1, footprint corner nearest the robot | +0.975 | -0.239 | +0.799 | 1.004 |
| **K2** | obstacle 2 centre (chair, turned +120.8 deg, w 0.43, seat 0.42, back 0.76) | +4.584 | -0.305 |  | 4.594 |
| **K2a** | obstacle 2, footprint corner nearest the robot | +4.291 | -0.231 | +4.115 | 4.297 |
| **K2b** | obstacle 2, footprint corner nearest the robot | +4.510 | -0.598 |  | 4.549 |
| **K3** | obstacle 3 centre (box, turned -38.7 deg, w 0.38, d 0.22, h 0.72) | +4.658 | +5.083 |  | 6.894 |
| **K3a** | obstacle 3, footprint corner nearest the robot | +4.442 | +5.115 |  | 6.774 |
| **K3b** | obstacle 3, footprint corner nearest the robot | +4.736 | +4.879 |  | 6.800 |
| **K4** | obstacle 4 centre (bin, r 0.14, h 0.90) | +0.947 | +1.103 |  | 1.453 |
| **K5** | obstacle 5 centre (chair, turned -2.0 deg, w 0.43, seat 0.43, back 0.77) | -0.565 | +0.827 |  | 1.001 |
| **K5a** | obstacle 5, footprint corner nearest the robot | -0.359 | +0.606 |  | 0.704 |
| **K5b** | obstacle 5, footprint corner nearest the robot | -0.786 | +0.620 |  | 1.001 |
| **K6** | obstacle 6 centre (pole, r 0.05, h 1.22, base_r 0.18) | +6.078 | +1.706 |  | 6.313 |
| **K7** | obstacle 7 centre (box, turned -48.4 deg, w 0.59, d 0.56, h 0.56) | +2.055 | +2.832 |  | 3.499 |
| **K7a** | obstacle 7, footprint corner nearest the robot | +2.043 | +2.426 |  | 3.172 |
| **K7b** | obstacle 7, footprint corner nearest the robot | +1.651 | +2.868 |  | 3.309 |

\* for points close to the line: the along distance measured from the Kobuki's rim on the camera side (the rim is 0.176 m in front of the centre).

## Cross-check distances (straight tape, point to point)

| from | to | metres |
|---|---|---:|
| O | B | 2.519 |
| TC | B | 0.348 |
| TE | B | 0.685 |
| O | TC | 2.279 |
| O | TE | 1.874 |

## Accuracy

Simulation (docs/REAL_TEACHER_TEST.md): 0.5 cm of bottle error or 0.5 deg of robot heading error was harmless; 1.5 deg of heading (~3 cm sideways at the bottle) or 1.5 cm of start error cost a quarter of the grasps, and a missed grasp often knocks the bottle over.
