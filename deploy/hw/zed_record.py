"""ZED 2 camera source for the robot runtime, and Phase B recordings of real depth, masks and timing.

`ZedSource.grab()` returns what deploy/patrick_adapter.run() expects:
    {"depth" (H, W) m (rectified left, NaN = invalid), "bottle_mask" (H, W) bool, "calib" {fx, fy, cx, cy},
     "t": time.monotonic() of the image EXPOSURE (ZED image timestamp mapped to this host's clock),
     "confidence" (H, W) 0..100 (ZED: lower = more confident), "rgb" (H, W, 3) uint8, "zed_ts_ns"}
The bottle mask comes from `detector(rgb, depth) -> bool mask` (none is bundled: pass --detector module:function;
without one the mask is empty and the runtime waits).

Record (Phase B, docs/HARDWARE_PROTOCOL.md): frames at the policy rate with the robot state read at the same moment,
for (1) timing: exposure -> host receive -> robot state ages; (2) perception: real depth holes / noise / confidence on
clear, labelled and partly occluded bottles, detector masks; (3) dock pose error: odometry pose of each frame.

    scripts/py.sh deploy/hw/zed_record.py --out recordings/<name> --seconds 30 [--detector mymod:detect]
                                         [--depth-mode PERFORMANCE] [--confidence 50] [--with-robot] [--mock]
Writes <out>/frame_00000.npz ... (depth float16 m, confidence uint8, rgb jpeg bytes, mask, timestamps, robot state)
and <out>/timing.json (exposure-to-receive latency, grab period, robot-state age statistics). Requires pyzed (ZED
SDK Python API) except with --mock. Written against the ZED SDK 4.x API; not run on a camera from this PC.
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "patrick_robot"))


class ZedSource:
    def __init__(self, resolution="HD720", fps=30, depth_mode="PERFORMANCE", confidence=50, detector=None):
        import pyzed.sl as sl
        self.sl = sl
        self.cam = sl.Camera()
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, resolution)
        init.camera_fps = fps
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
        init.coordinate_units = sl.UNIT.METER
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {err}")
        self.rt = sl.RuntimeParameters()
        self.rt.confidence_threshold = int(confidence)
        self.img, self.dep, self.conf = sl.Mat(), sl.Mat(), sl.Mat()
        info = self.cam.get_camera_information()
        cc = getattr(info, "camera_configuration", info)
        lc = cc.calibration_parameters.left_cam
        self.calib = {"fx": float(lc.fx), "fy": float(lc.fy), "cx": float(lc.cx), "cy": float(lc.cy)}
        self.detector = detector

    def grab(self):
        sl = self.sl
        if self.cam.grab(self.rt) != sl.ERROR_CODE.SUCCESS:
            return None
        host_now = time.monotonic()
        ts = self.cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        now = self.cam.get_timestamp(sl.TIME_REFERENCE.CURRENT).get_nanoseconds()
        self.cam.retrieve_image(self.img, sl.VIEW.LEFT)
        self.cam.retrieve_measure(self.dep, sl.MEASURE.DEPTH)
        self.cam.retrieve_measure(self.conf, sl.MEASURE.CONFIDENCE)
        rgb = self.img.get_data()[..., :3][..., ::-1].copy()          # BGRA -> RGB
        depth = self.dep.get_data().astype(np.float32)
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        conf = self.conf.get_data().astype(np.float32)
        mask = self.detector(rgb, depth) if self.detector else np.zeros(depth.shape, bool)
        return {"depth": depth, "bottle_mask": np.asarray(mask, bool), "calib": self.calib, "rgb": rgb,
                "confidence": conf, "t": host_now - (now - ts) * 1e-9, "t_receive": host_now, "zed_ts_ns": int(ts)}

    def close(self):
        self.cam.close()


class MockSource:
    """Synthetic frames (floor plane + a box) with a fixed 60 ms exposure-to-receive delay: tests the recorder."""

    def __init__(self, detector=None, W=1280, H=720):
        self.W, self.H, self.k = W, H, 0
        self.calib = {"fx": 700.0, "fy": 700.0, "cx": W / 2, "cy": H / 2}
        self.detector = detector

    def grab(self):
        time.sleep(1 / 30)
        self.k += 1
        v = np.arange(self.H)[:, None].repeat(self.W, 1).astype(np.float32)
        depth = np.where(v > self.H / 2, 0.45 * 700 / np.maximum(v - self.H / 2, 1), np.nan).astype(np.float32)
        depth[300:420, 600:680] = 1.2
        mask = np.zeros(depth.shape, bool)
        mask[300:420, 600:680] = True
        now = time.monotonic()
        return {"depth": depth, "bottle_mask": mask, "calib": self.calib, "rgb": np.zeros((self.H, self.W, 3), np.uint8),
                "confidence": np.full(depth.shape, 10.0, np.float32), "t": now - 0.06, "t_receive": now,
                "zed_ts_ns": int(self.k * 33e6)}

    def close(self):
        pass


def load_detector(spec):
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def record(src, out: Path, seconds: float, rate: float, robot=None):
    out.mkdir(parents=True, exist_ok=True)
    period = 1.0 / rate
    lat, per, age_arm, age_base, last = [], [], [], [], None
    k, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < seconds:
        fr = src.grab()
        if fr is None:
            continue
        if last is not None and fr["t"] - last < 0.9 * period:
            continue                                     # keep ~policy rate
        if last is not None:
            per.append(fr["t"] - last)
        last = fr["t"]
        lat.append(fr["t_receive"] - fr["t"])
        state = {}
        if robot is not None:
            robot.tick(robot.arm.target if robot.arm else None, (0.0, 0.0), phase="zed_record")
            st, bs = robot.arm_state, robot.base.state() if robot.base else None
            now = time.monotonic()
            if st is not None:
                state.update({"q": st.q, "load": st.load, "arm_t": st.t})
                age_arm.append(now - st.t)
            if bs is not None:
                state.update({"odom": [bs.x, bs.y, bs.yaw], "v": bs.v, "w": bs.w, "base_t": bs.t,
                              "kobuki_stamp_ms": bs.stamp_ms})
                age_base.append(now - bs.t)
        buf = io.BytesIO()
        try:
            from PIL import Image
            Image.fromarray(fr["rgb"]).save(buf, format="JPEG", quality=90)
        except ImportError:
            pass
        np.savez_compressed(out / f"frame_{k:05d}.npz", depth=fr["depth"].astype(np.float16),
                            confidence=np.clip(fr["confidence"], 0, 100).astype(np.uint8), mask=fr["bottle_mask"],
                            rgb_jpeg=np.frombuffer(buf.getvalue(), np.uint8), calib=json.dumps(fr["calib"]),
                            t=fr["t"], t_receive=fr["t_receive"], zed_ts_ns=fr["zed_ts_ns"],
                            state=json.dumps(state, default=float))
        k += 1
    q = lambda v: {"n": len(v), "mean_ms": 1e3 * float(np.mean(v)), "p50_ms": 1e3 * float(np.median(v)),
                   "p95_ms": 1e3 * float(np.percentile(v, 95)), "max_ms": 1e3 * float(np.max(v))} if v else None
    timing = {"frames": k, "exposure_to_receive": q(lat), "frame_period": q(per), "arm_state_age": q(age_arm),
              "base_state_age": q(age_base),
              "note": "exposure_to_receive = host receive time - ZED image timestamp (mapped to the host clock)"}
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    return timing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--detector", default=None)
    ap.add_argument("--resolution", default="HD720")
    ap.add_argument("--depth-mode", default="PERFORMANCE")
    ap.add_argument("--confidence", type=int, default=50)
    ap.add_argument("--with-robot", action="store_true", help="read Patrick's state with every frame")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    det = load_detector(a.detector)
    src = MockSource(det) if a.mock else ZedSource(a.resolution, 30, a.depth_mode, a.confidence, det)
    robot = None
    try:
        if a.with_robot:
            from patrick_robot.robot import Robot
            robot = Robot.connect(mock=a.mock, log_name="zed_record")
        print(json.dumps(record(src, Path(a.out), a.seconds, a.rate, robot), indent=1))
    finally:
        src.close()
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    main()
