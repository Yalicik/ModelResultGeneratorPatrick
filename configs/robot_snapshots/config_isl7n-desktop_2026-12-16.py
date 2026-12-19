"""Every robot constant in one place: ports, joint order, home pose, limits.

Edit THIS file when the hardware changes (re-calibration, new limits).
Nothing else in the package hard-codes a number about the robot.
"""
import math

# ── Serial ports ─────────────────────────────────────────────────────────────
# by-id paths never swap between boots (both adapters are FTDI chips, so the
# raw /dev/ttyUSB0 / ttyUSB1 numbers can).
ARM_PORT = '/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A5069RR4-if00-port0'
ARM_BAUD = 115200
KOBUKI_PORT = '/dev/serial/by-id/usb-Yujin_Robot_iClebo_Kobuki_kobuki_A702GDL9-if00-port0'
KOBUKI_BAUD = 115200

# ── Arm joints ───────────────────────────────────────────────────────────────
# Order used by EVERY vector in this package (and by the Arduino firmware).
# Units: radians. Signs/zeros: the ones the firmware reports (see README).
JOINT_NAMES = ['Joint1', 'Joint2', 'Joint3', 'Joint4', 'Joint5R', 'Joint5L']
#               base yaw  shoulder  elbow     wrist     gripper R  gripper L
#               stepper   DC motor  RX-64 #1  RX-64 #2  AX-18 #4   AX-18 #5

# Joint3 wire angle = raw servo angle + this offset. Both are in radians.
JOINT3_CONTROLLER_OFFSET_RAD = math.radians(77.5)

# Joint3 HOME measured on 2026-12-16 at 220.11 servo degrees.
HOME = [math.pi / 4, 0.0, 5.1943, 0.0, -0.9, 0.9]

# (lower, upper) in radians. Targets outside are CLAMPED, never rejected.
# Measured on the robot 2026-12-14 with a ~3 deg margin.
JOINT_LIMITS = [
    # Joint1: open-loop stepper with no encoder and mechanically locked at
    # 45 deg -> pinned. Widen only after it is unlocked (and re-homed with Z).
    (math.pi / 4, math.pi / 4),
    # Joint2: DC shoulder, firmware window is +/-90 deg; keep 5 deg inside.
    (-1.48, 1.48),
    # Joint3 elbow: 15 to 190 raw servo degrees.
    (math.radians(15.0) + JOINT3_CONTROLLER_OFFSET_RAD,
     math.radians(190.0) + JOINT3_CONTROLLER_OFFSET_RAD),
    (0.16, 3.89),    # Joint4 wrist: raw 10 .. ~224 deg (home 0 -> clamps to 0.16)
    # Gripper (verified 2026-06-11): open -0.93 / +0.93, closed -0.30 / +0.30.
    (-0.93, -0.30),
    (0.30, 0.93),
]

# Max speed the SAFETY layer lets any target move at (rad/s per joint).
# The shoulder firmware itself also caps at 8 deg/s (0.14 rad/s).
JOINT_MAX_VEL = [0.0, 0.12, 0.6, 0.8, 1.5, 1.5]

ARM_STREAM_HZ = 25        # firmware is tuned for W lines at ~25 Hz

# Servo IDs that must answer a ping before the arm may be enabled. The
# firmware reports a silent servo as "raw 0 deg" in its state line, which a
# model would take as a real position -> refuse to run instead.
# Add 4 and 5 once the gripper (AX-18) cable is fixed.
REQUIRED_SERVO_IDS = [1, 2]

# Dynamixel ID behind each joint (None = not a Dynamixel). Joints whose servo
# does not answer the ping at enable() are FROZEN: their goal never changes,
# because every changed goal makes the firmware wait for a reply that never
# comes, and the Mega's 64-byte serial buffer overflows meanwhile (-> lost
# commands, "ERR W parse"). observe() marks them in 'arm_valid'.
JOINT_SERVO_ID = [None, None, 1, 2, 4, 5]

# ── Kobuki base ──────────────────────────────────────────────────────────────
WHEEL_BASE = 0.23              # m, wheel to wheel
TICK_TO_M = 0.002436916871363930 * 0.035   # rad/tick * wheel radius (m)
BASE_MAX_V = 0.25              # m/s   (hardware can do ~0.7; keep it slow)
BASE_MAX_W = 1.0               # rad/s
BASE_MAX_ACC_V = 0.5           # m/s^2 (smoothing so the arm does not whip)
BASE_MAX_ACC_W = 2.0           # rad/s^2
BASE_CMD_TIMEOUT = 0.5         # s without a new command -> base stops
BASE_SEND_HZ = 20
