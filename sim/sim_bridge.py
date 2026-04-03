#!/usr/bin/env python3
"""
Visual simulation bridge for macOS development.

Same HTTP API as mock_bridge.py, but renders a Unitree G1 robot in MuJoCo
with full physics (gravity, ground contact, joint dynamics). PD control
holds the standing pose while velocity commands move the base kinematically.

On real hardware the GR00T WBC neural network handles both balancing and gait
generation; here PD torques keep the robot upright and voice-driven velocities
are applied directly to the root body position/yaw.

Usage:
    uv run python sim/sim_bridge.py [--port 8765]
"""

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ASSETS_DIR = Path(__file__).parent / "assets"
SCENE_XML = str(ASSETS_DIR / "scene_29dof.xml")

SIM_DT = 0.002

last_cmd = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
velocity = np.zeros(3)
activated = False
held = True

_actuator_joint_ids = None
_target_joint_pos = None
_kp = None
_kd = None
_last_log_time = 0.0


def _read_body(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", 0))
    if length == 0:
        return {}
    return json.loads(handler.rfile.read(length))


def _respond(handler: BaseHTTPRequestHandler, code: int, body: dict):
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.end_headers()
    handler.wfile.write(json.dumps(body).encode())


class SimBridgeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        global last_cmd, velocity, activated, held
        try:
            data = _read_body(self)
        except (json.JSONDecodeError, ValueError) as e:
            _respond(self, 400, {"error": f"Bad JSON: {e}"})
            return

        if self.path == "/move":
            if not activated:
                _respond(self, 400, {"error": "Robot not activated. POST /activate first."})
                return
            vx = float(data.get("vx", 0.0))
            vy = float(data.get("vy", 0.0))
            vyaw = float(data.get("vyaw", 0.0))
            last_cmd = {"vx": vx, "vy": vy, "vyaw": vyaw}
            velocity[:] = [vx, vy, vyaw]
            print(f"[SIM] MOVE  vx={vx:.2f}  vy={vy:.2f}  vyaw={vyaw:.2f}", flush=True)
            _respond(self, 200, {"ok": True, "vx": vx, "vy": vy, "vyaw": vyaw})

        elif self.path == "/stop":
            last_cmd = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            velocity[:] = 0.0
            print("[SIM] STOP", flush=True)
            _respond(self, 200, {"ok": True, "stopped": True})

        elif self.path == "/activate":
            activated = True
            held = True
            print("[SIM] ACTIVATE", flush=True)
            _respond(self, 200, {"ok": True, "activated": True})

        elif self.path == "/deactivate":
            activated = False
            velocity[:] = 0.0
            print("[SIM] DEACTIVATE", flush=True)
            _respond(self, 200, {"ok": True, "deactivated": True})

        elif self.path == "/key":
            key = data.get("key", "")
            if not key:
                _respond(self, 400, {"error": "Missing 'key' field"})
                return
            if key == "9":
                held = not held
                print(f"[SIM] {'HOLD' if held else 'RELEASE'}", flush=True)
            else:
                print(f"[SIM] KEY '{key}'", flush=True)
            _respond(self, 200, {"ok": True, "key": key})

        else:
            _respond(self, 404, {"error": f"Unknown endpoint: {self.path}"})

    def do_GET(self):
        if self.path == "/status":
            _respond(self, 200, {
                "ok": True,
                "last_cmd": last_cmd,
                "actual_cmd": velocity.tolist(),
                "activated": activated,
                "held": held,
                "policy_connected": True,
                "sim": True,
            })
        else:
            _respond(self, 404, {"error": f"Unknown endpoint: {self.path}"})

    def log_message(self, fmt, *args):
        pass


def start_bridge_server(port: int):
    HTTPServer.allow_reuse_address = True
    server = HTTPServer(("127.0.0.1", port), SimBridgeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"[SIM] Bridge server listening on http://127.0.0.1:{port}", flush=True)
    return server


def _yaw_from_quat(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_from_yaw(yaw):
    return np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])


def _control_callback(model, data):
    """PD joint control + kinematic base velocity."""
    global _last_log_time

    if _kp is None:
        return

    for i in range(model.nu):
        qpos_adr = model.jnt_qposadr[_actuator_joint_ids[i]]
        qvel_adr = model.jnt_dofadr[_actuator_joint_ids[i]]
        data.ctrl[i] = (
            _kp[i] * (_target_joint_pos[i] - data.qpos[qpos_adr])
            - _kd[i] * data.qvel[qvel_adr]
        )

    if activated and held:
        vx, vy, vyaw = velocity
        if abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(vyaw) > 1e-4:
            yaw = _yaw_from_quat(data.qpos[3:7])
            dt = model.opt.timestep
            data.qpos[0] += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            data.qpos[1] += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            new_yaw = yaw + vyaw * dt
            data.qpos[3:7] = _quat_from_yaw(new_yaw)

            now = time.monotonic()
            if now - _last_log_time > 2.0:
                print(
                    f"[SIM] pos=({data.qpos[0]:.2f}, {data.qpos[1]:.2f}) "
                    f"yaw={math.degrees(new_yaw):.1f}deg "
                    f"vel=({vx:.2f}, {vy:.2f}, {vyaw:.2f})",
                    flush=True,
                )
                _last_log_time = now


def run_simulation(port: int):
    global _actuator_joint_ids, _target_joint_pos, _kp, _kd

    print(f"[SIM] Loading G1 model from {SCENE_XML}", flush=True)
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)
    model.opt.timestep = SIM_DT

    model.actuator_ctrllimited[:] = 0

    mujoco.mj_forward(model, data)

    _actuator_joint_ids = [model.actuator(i).trnid[0] for i in range(model.nu)]

    _target_joint_pos = np.zeros(model.nu)
    for i in range(model.nu):
        _target_joint_pos[i] = data.qpos[model.jnt_qposadr[_actuator_joint_ids[i]]]

    _kp = np.zeros(model.nu)
    _kd = np.zeros(model.nu)
    for i in range(model.nu):
        jn = model.joint(_actuator_joint_ids[i]).name
        if "knee" in jn:
            _kp[i], _kd[i] = 300.0, 5.0
        elif "hip" in jn:
            _kp[i], _kd[i] = 200.0, 4.0
        elif "ankle" in jn:
            _kp[i], _kd[i] = 80.0, 3.0
        elif "waist" in jn:
            _kp[i], _kd[i] = 250.0, 5.0
        elif "shoulder" in jn:
            _kp[i], _kd[i] = 100.0, 3.0
        elif "elbow" in jn:
            _kp[i], _kd[i] = 60.0, 2.0
        elif "wrist" in jn:
            _kp[i], _kd[i] = 30.0, 1.0
        else:
            _kp[i], _kd[i] = 100.0, 2.0

    mujoco.set_mjcb_control(_control_callback)

    start_bridge_server(port)

    print("[SIM] Launching MuJoCo viewer (close the window to exit)...", flush=True)
    print("[SIM] Say 'get ready' then 'walk forward' / 'turn left' / 'stop' etc.", flush=True)

    mujoco.viewer.launch(model, data)

    print("[SIM] Viewer closed", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Visual simulation bridge for G1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_simulation(args.port)


if __name__ == "__main__":
    main()
