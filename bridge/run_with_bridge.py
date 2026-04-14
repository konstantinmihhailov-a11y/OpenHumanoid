#!/usr/bin/env python3
"""
Wrapper that starts the HTTP bridge server AND the G1 control loop
in the SAME Python process.

This avoids all CycloneDDS inter-process networking issues because
the bridge publisher and the control loop's ROSKeyboardDispatcher
subscriber share the same ROS2 node in-process.

Usage (inside the WBC Docker container):
    python3 /tmp/run_with_bridge.py [--port 8765] [-- <control loop args>]

Example:
    python3 /tmp/run_with_bridge.py --port 8765 -- --keyboard-dispatcher-type ros
    python3 /tmp/run_with_bridge.py -- --interface real --keyboard-dispatcher-type ros
"""

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import String

KEYBOARD_INPUT_TOPIC = "/keyboard_input"

key_pub = None
_node = None
_wbc_policy = None
arm_controller = None
hand_controller = None
_state_sub = None
_policy_status_sub = None
_joint_safety_sub = None
_sim_mode = False
_sim_anchor_enabled = True
_sim_anchor_release_mode = os.environ.get("SIM_ANCHOR_RELEASE_MODE", "activate").strip().lower()
_sim_anchor_release_delay_s = float(os.environ.get("SIM_ANCHOR_RELEASE_DELAY_S", "1.0"))
_sim_anchor_release_timer = None
_sim_anchor_release_lock = threading.Lock()
_last_cmd = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
_last_arm_cmd = {"ok": False, "message": "No arm command issued yet."}
_last_hand_cmd = {"ok": False, "message": "No hand command issued yet."}
_last_wave_cmd = {"ok": False, "message": "No wave executed yet."}
_last_pick_sequence = {"ok": False, "message": "No pick sequence executed yet."}
_latest_env_state = None
_latest_policy_status = None
_latest_joint_safety = None
_sim_camera_client = None
_sim_camera_lock = threading.Lock()


class SimCameraClient:
    def __init__(self, host: str, port: int):
        try:
            import msgpack
            import zmq
        except ImportError as exc:
            raise RuntimeError(
                "Sim camera streaming requires 'msgpack' and 'pyzmq' in the bridge environment."
            ) from exc

        self._msgpack = msgpack
        self._zmq = zmq
        self.host = host
        self.port = port
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.RCVHWM, 3)
        self.socket.connect(f"tcp://{host}:{port}")
        self.poller = zmq.Poller()
        self.poller.register(self.socket, zmq.POLLIN)
        self.last_message = None
        self.lock = threading.Lock()

    def read_message(self, timeout_s: float = 1.5) -> dict:
        with self.lock:
            deadline = time.monotonic() + timeout_s
            while True:
                remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
                if remaining_ms == 0 and self.last_message is not None:
                    return self.last_message
                events = dict(self.poller.poll(remaining_ms))
                if self.socket in events:
                    packed = self.socket.recv()
                    self.last_message = self._msgpack.unpackb(packed, raw=False)
                    return self.last_message
                if self.last_message is not None:
                    return self.last_message
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for sim camera data from tcp://{self.host}:{self.port}"
                    )

    def capture_png(self, camera_name: str, timeout_s: float = 1.5) -> tuple[str, bytes]:
        message = self.read_message(timeout_s=timeout_s)
        images = message.get("images", {})
        if not images:
            raise RuntimeError("Sim camera stream is connected but no images have been published yet.")

        selected_camera = camera_name
        encoded_image = images.get(camera_name)
        if encoded_image is None:
            selected_camera, encoded_image = next(iter(images.items()))

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required to decode the sim camera stream.") from exc

        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required to encode PNG camera snapshots.") from exc

        jpg_bytes = base64.b64decode(encoded_image)
        decoded = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError(f"Failed to decode the published sim image for camera '{selected_camera}'.")

        png_buffer = io.BytesIO()
        Image.fromarray(decoded).save(png_buffer, format="PNG")
        return selected_camera, png_buffer.getvalue()


class ArmIKController:
    def __init__(self, config):
        from decoupled_wbc.control.main.constants import (
            CONTROL_GOAL_TOPIC,
            DEFAULT_BASE_HEIGHT,
            DEFAULT_NAV_CMD,
        )
        from decoupled_wbc.control.robot_model.instantiation.g1 import instantiate_g1_robot_model
        from decoupled_wbc.control.robot_model.robot_model import ReducedRobotModel
        from decoupled_wbc.control.teleop.solver.body.body_ik_solver import BodyIKSolver
        from decoupled_wbc.control.teleop.solver.body.body_ik_solver_settings import BodyIKSolverSettings
        from decoupled_wbc.control.utils.ros_utils import ROSMsgPublisher

        waist_location = "lower_and_upper_body" if getattr(config, "enable_waist", False) else "lower_body"
        self.full_robot = instantiate_g1_robot_model(
            waist_location=waist_location,
            high_elbow_pose=getattr(config, "high_elbow_pose", False),
        )
        self.upper_body_robot = ReducedRobotModel.from_active_groups(self.full_robot, ["upper_body"])
        self.body_ik_solver = BodyIKSolver(BodyIKSolverSettings())
        self.body_ik_solver.register_robot(self.upper_body_robot)
        self.control_publisher = ROSMsgPublisher(CONTROL_GOAL_TOPIC)

        self.left_frame = self.full_robot.supplemental_info.hand_frame_names["left"]
        self.right_frame = self.full_robot.supplemental_info.hand_frame_names["right"]
        self.upper_body_indices = self.full_robot.get_joint_group_indices("upper_body")
        self.default_base_height = float(DEFAULT_BASE_HEIGHT)
        self.default_nav_cmd = np.asarray(DEFAULT_NAV_CMD, dtype=np.float64)

        q_full = self.upper_body_robot.reduced_to_full_configuration(self.body_ik_solver.configuration.q.copy())
        self.full_robot.cache_forward_kinematics(q_full, auto_clip=False)
        self.default_targets = {
            self.left_frame: self.full_robot.frame_placement(self.left_frame).np.copy(),
            self.right_frame: self.full_robot.frame_placement(self.right_frame).np.copy(),
        }
        self.last_targets = {name: pose.copy() for name, pose in self.default_targets.items()}

    def command_pose(self, payload: dict) -> dict:
        wrist_pose = payload.get("wrist_pose")
        if wrist_pose is None:
            raise ValueError("Missing 'wrist_pose' field")

        flat_pose = np.asarray(wrist_pose, dtype=np.float64).reshape(-1)
        active_arm = str(payload.get("active_arm", "right")).lower()
        body_data, resolved_pose = self._body_data_from_payload(flat_pose, active_arm)

        q_reduced = self.body_ik_solver(body_data)
        q_full = self.upper_body_robot.reduced_to_full_configuration(q_reduced)
        target_upper_body_pose = np.asarray(q_full[self.upper_body_indices], dtype=np.float64)

        t_now = time.monotonic()
        move_time_s = float(payload.get("move_time_s", 1.5))
        target_time = float(payload.get("target_time", t_now + move_time_s))

        goal = {
            "target_upper_body_pose": target_upper_body_pose,
            "wrist_pose": resolved_pose,
            "target_time": target_time,
            "timestamp": t_now,
        }
        if "base_height_command" in payload and payload.get("base_height_command") is not None:
            goal["base_height_command"] = float(payload["base_height_command"])
        if "navigate_cmd" in payload and payload.get("navigate_cmd") is not None:
            goal["navigate_cmd"] = np.asarray(payload["navigate_cmd"], dtype=np.float64)
        self.control_publisher.publish(goal)
        self.last_targets = {name: pose.copy() for name, pose in body_data.items()}

        return {
            "ok": True,
            "active_arm": active_arm,
            "frame": payload.get("frame", "base_link"),
            "move_time_s": move_time_s,
            "target_time": target_time,
            "target_upper_body_pose": target_upper_body_pose.tolist(),
            "wrist_pose": resolved_pose.tolist(),
            "frame_names": {"left": self.left_frame, "right": self.right_frame},
        }

    def _body_data_from_payload(self, flat_pose: np.ndarray, active_arm: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
        resolved_pose = self._resolve_pose14(flat_pose, active_arm)
        return {
            self.left_frame: self._pose7_to_matrix(resolved_pose[:7]),
            self.right_frame: self._pose7_to_matrix(resolved_pose[7:]),
        }, resolved_pose

    def _resolve_pose14(self, flat_pose: np.ndarray, active_arm: str) -> np.ndarray:
        if flat_pose.size == 14:
            return flat_pose.astype(np.float64)
        if flat_pose.size != 7:
            raise ValueError("'wrist_pose' must contain either 7 values for one arm or 14 values for both arms")

        if active_arm not in {"left", "right"}:
            raise ValueError("'active_arm' must be either 'left' or 'right' when sending a single-arm wrist pose")

        left_pose = self._matrix_to_pose7(self.last_targets[self.left_frame])
        right_pose = self._matrix_to_pose7(self.last_targets[self.right_frame])
        if active_arm == "left":
            left_pose = flat_pose.astype(np.float64)
        else:
            right_pose = flat_pose.astype(np.float64)
        return np.concatenate([left_pose, right_pose])

    def _pose7_to_matrix(self, pose7: np.ndarray) -> np.ndarray:
        if pose7.shape[0] != 7:
            raise ValueError(f"Expected pose vector of length 7, got {pose7.shape[0]}")
        x, y, z, qw, qx, qy, qz = pose7.tolist()
        quat = np.asarray([qx, qy, qz, qw], dtype=np.float64)
        norm = np.linalg.norm(quat)
        if norm == 0.0:
            raise ValueError("Quaternion norm must be non-zero")
        quat /= norm
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = R.from_quat(quat).as_matrix()
        matrix[:3, 3] = [x, y, z]
        return matrix

    def _matrix_to_pose7(self, matrix: np.ndarray) -> np.ndarray:
        quat_xyzw = R.from_matrix(matrix[:3, :3]).as_quat()
        return np.asarray(
            [
                matrix[0, 3],
                matrix[1, 3],
                matrix[2, 3],
                quat_xyzw[3],
                quat_xyzw[0],
                quat_xyzw[1],
                quat_xyzw[2],
            ],
            dtype=np.float64,
        )

    def default_wrist_pose(self, active_arm: str) -> np.ndarray:
        if active_arm not in {"left", "right"}:
            raise ValueError("'active_arm' must be either 'left' or 'right'.")
        frame = self.left_frame if active_arm == "left" else self.right_frame
        return self._matrix_to_pose7(self.default_targets[frame]).copy()

    def build_wave_poses(
        self,
        active_arm: str,
        *,
        cycles: int = 2,
        forward_offset_m: float = 0.08,
        lateral_offset_m: float = 0.04,
        raise_height_m: float = 0.18,
        amplitude_m: float = 0.10,
    ) -> list[tuple[str, np.ndarray]]:
        if active_arm not in {"left", "right"}:
            raise ValueError("'active_arm' must be either 'left' or 'right'.")

        side_sign = 1.0 if active_arm == "left" else -1.0
        home_pose = self.default_wrist_pose(active_arm)

        wave_center = home_pose.copy()
        wave_center[0] += forward_offset_m
        wave_center[1] += side_sign * lateral_offset_m
        wave_center[2] += raise_height_m

        wave_out = wave_center.copy()
        wave_out[1] += side_sign * 0.5 * amplitude_m

        wave_in = wave_center.copy()
        wave_in[1] -= side_sign * 0.5 * amplitude_m

        stages: list[tuple[str, np.ndarray]] = [("raise_hand", wave_center)]
        for idx in range(cycles):
            stages.append((f"wave_out_{idx + 1}", wave_out.copy()))
            stages.append((f"wave_in_{idx + 1}", wave_in.copy()))
        stages.append(("return_home", home_pose))
        return stages


class HandController:
    OPEN_TEMPLATE = np.zeros(7, dtype=np.float64)
    RIGHT_CLOSE_TEMPLATE = np.asarray([0.20, -0.40, -1.05, 1.00, 1.18, 1.00, 1.18], dtype=np.float64)
    LEFT_CLOSE_TEMPLATE = np.asarray([-0.20, 0.40, 1.05, -1.00, -1.18, -1.00, -1.18], dtype=np.float64)

    def __init__(self, config):
        if not getattr(config, "with_hands", True):
            raise RuntimeError("Hand control is disabled. Start the bridge/control loop with --with_hands.")

        from decoupled_wbc.control.envs.g1.utils.command_sender import HandCommandSender

        self.senders = {
            "left": HandCommandSender(is_left=True),
            "right": HandCommandSender(is_left=False),
        }
        self.last_commands = {
            "left": self.OPEN_TEMPLATE.copy(),
            "right": self.OPEN_TEMPLATE.copy(),
        }

    def command(self, payload: dict) -> dict:
        active_arm = str(payload.get("active_arm", "right")).lower()
        if active_arm not in {"left", "right"}:
            raise ValueError("'active_arm' must be either 'left' or 'right'.")

        if "hand_q" in payload:
            command = np.asarray(payload["hand_q"], dtype=np.float64).reshape(-1)
            if command.size != 7:
                raise ValueError("'hand_q' must contain exactly 7 joint values.")
            posture = str(payload.get("posture", "custom"))
        else:
            posture = str(payload.get("posture", "open")).lower()
            command = self._posture_command(active_arm, posture, float(payload.get("gripper_width", 0.08)))

        self.senders[active_arm].send_command(command)
        self.last_commands[active_arm] = command.copy()
        return {
            "ok": True,
            "active_arm": active_arm,
            "posture": posture,
            "hand_q": command.tolist(),
            "message": f"Sent {posture} command to the {active_arm} hand.",
        }

    def _posture_command(self, active_arm: str, posture: str, gripper_width: float) -> np.ndarray:
        if posture in {"open", "release"}:
            return self.OPEN_TEMPLATE.copy()
        if posture in {"close", "grasp"}:
            close_template = self.LEFT_CLOSE_TEMPLATE if active_arm == "left" else self.RIGHT_CLOSE_TEMPLATE
            normalized_width = np.clip((gripper_width - 0.02) / 0.10, 0.0, 1.0)
            close_scale = 1.0 - 0.55 * normalized_width
            return close_template * close_scale
        raise ValueError("'posture' must be one of: open, release, close, grasp, custom")


def _sleep_if_needed(duration_s: float) -> None:
    if duration_s > 0.0:
        time.sleep(duration_s)


def _execute_pick_sequence(payload: dict) -> dict:
    global _last_arm_cmd, _last_hand_cmd

    if arm_controller is None:
        return {"ok": False, "error": "Arm IK controller is not ready yet."}

    active_arm = str(payload.get("active_arm", "right")).lower()
    if active_arm not in {"left", "right"}:
        return {"ok": False, "error": "'active_arm' must be either 'left' or 'right'."}

    pregrasp_pose = payload.get("pregrasp_pose")
    grasp_pose = payload.get("grasp_pose")
    retreat_pose = payload.get("retreat_pose")
    if pregrasp_pose is None or grasp_pose is None or retreat_pose is None:
        return {
            "ok": False,
            "error": "'pregrasp_pose', 'grasp_pose', and 'retreat_pose' are all required for /manipulation/pick_sequence.",
        }

    stages = []
    frame = payload.get("frame", "base_link")
    base_height_command = payload.get("base_height_command")
    navigate_cmd = payload.get("navigate_cmd")
    settle_time_s = float(payload.get("settle_time_s", 0.35))
    grip_settle_s = float(payload.get("grip_settle_s", 0.5))
    gripper_width = float(payload.get("gripper_width", 0.08))
    open_hand_first = bool(payload.get("open_hand_first", True))
    close_hand = bool(payload.get("close_hand", True))

    def append_stage(name: str, result: dict, detail: str) -> bool:
        stages.append({"name": name, "ok": bool(result.get("ok")), "detail": detail, "result": result})
        return bool(result.get("ok"))

    def arm_stage(name: str, wrist_pose: list[float], move_time_key: str, default_move_time: float) -> bool:
        nonlocal frame, active_arm, base_height_command, navigate_cmd
        request = {
            "active_arm": active_arm,
            "frame": frame,
            "move_time_s": float(payload.get(move_time_key, default_move_time)),
            "wrist_pose": wrist_pose,
        }
        if base_height_command is not None:
            request["base_height_command"] = float(base_height_command)
        if navigate_cmd is not None:
            request["navigate_cmd"] = navigate_cmd
        try:
            result = arm_controller.command_pose(request)
        except Exception as exc:
            result = {"ok": False, "error": f"Arm stage '{name}' failed: {exc}"}
        if result.get("ok"):
            _last_arm_cmd = result
            _sleep_if_needed(float(result.get("move_time_s", 0.0)) + settle_time_s)
        return append_stage(name, result, f"Moved the {active_arm} wrist to the {name.replace('_', ' ')} pose.")

    def hand_stage(name: str, posture: str, wait_s: float) -> bool:
        nonlocal active_arm, gripper_width
        if hand_controller is None:
            result = {"ok": False, "error": "Hand controller is not ready yet. Restart the bridge with hand support enabled."}
            return append_stage(name, result, result["error"])
        try:
            result = hand_controller.command(
                {
                    "active_arm": active_arm,
                    "posture": posture,
                    "gripper_width": gripper_width,
                }
            )
        except Exception as exc:
            result = {"ok": False, "error": f"Hand stage '{name}' failed: {exc}"}
        if result.get("ok"):
            _last_hand_cmd = result
            _sleep_if_needed(wait_s)
        return append_stage(name, result, f"Sent a {posture} command to the {active_arm} hand.")

    if open_hand_first and not hand_stage("open_hand", "open", float(payload.get("hand_open_settle_s", 0.25))):
        return {"ok": False, "active_arm": active_arm, "stages": stages, "error": stages[-1]["result"].get("error", "Failed to open the hand.")}
    if not arm_stage("move_pregrasp", pregrasp_pose, "pregrasp_move_time_s", 1.6):
        return {"ok": False, "active_arm": active_arm, "stages": stages, "error": stages[-1]["result"].get("error", "Failed to reach pregrasp pose.")}
    if not arm_stage("move_grasp", grasp_pose, "grasp_move_time_s", 1.0):
        return {"ok": False, "active_arm": active_arm, "stages": stages, "error": stages[-1]["result"].get("error", "Failed to descend to grasp pose.")}
    if close_hand and not hand_stage("close_hand", "grasp", grip_settle_s):
        return {"ok": False, "active_arm": active_arm, "stages": stages, "error": stages[-1]["result"].get("error", "Failed to close the hand.")}
    if not arm_stage("move_retreat", retreat_pose, "retreat_move_time_s", 1.4):
        return {"ok": False, "active_arm": active_arm, "stages": stages, "error": stages[-1]["result"].get("error", "Failed to retreat after grasp.")}

    return {
        "ok": True,
        "active_arm": active_arm,
        "frame": frame,
        "gripper_width": gripper_width,
        "stages": stages,
        "message": "Executed pregrasp, descend, hand close, and retreat through the bridge.",
    }


def _execute_wave(payload: dict) -> dict:
    global _last_arm_cmd

    if arm_controller is None:
        return {"ok": False, "error": "Arm IK controller is not ready yet."}

    active_arm = str(payload.get("active_arm", "right")).lower()
    if active_arm not in {"left", "right"}:
        return {"ok": False, "error": "'active_arm' must be either 'left' or 'right'."}

    cycles = max(1, min(int(payload.get("cycles", 2)), 4))
    amplitude_m = float(np.clip(float(payload.get("amplitude_m", 0.10)), 0.03, 0.16))
    raise_height_m = float(np.clip(float(payload.get("raise_height_m", 0.18)), 0.10, 0.30))
    forward_offset_m = float(np.clip(float(payload.get("forward_offset_m", 0.08)), 0.00, 0.20))
    lateral_offset_m = float(np.clip(float(payload.get("lateral_offset_m", 0.04)), 0.00, 0.12))
    raise_move_time_s = float(np.clip(float(payload.get("raise_move_time_s", 0.9)), 0.2, 2.0))
    swing_move_time_s = float(np.clip(float(payload.get("swing_move_time_s", 0.35)), 0.15, 1.0))
    return_move_time_s = float(np.clip(float(payload.get("return_move_time_s", 0.8)), 0.2, 2.0))
    settle_time_s = float(np.clip(float(payload.get("settle_time_s", 0.12)), 0.0, 1.0))
    frame = payload.get("frame", "base_link")
    base_height_command = payload.get("base_height_command")
    navigate_cmd = payload.get("navigate_cmd")

    sequence = arm_controller.build_wave_poses(
        active_arm,
        cycles=cycles,
        forward_offset_m=forward_offset_m,
        lateral_offset_m=lateral_offset_m,
        raise_height_m=raise_height_m,
        amplitude_m=amplitude_m,
    )

    stages = []
    for stage_name, wrist_pose in sequence:
        if stage_name == "raise_hand":
            move_time_s = raise_move_time_s
        elif stage_name == "return_home":
            move_time_s = return_move_time_s
        else:
            move_time_s = swing_move_time_s

        request = {
            "active_arm": active_arm,
            "frame": frame,
            "move_time_s": move_time_s,
            "wrist_pose": wrist_pose.tolist(),
        }
        if base_height_command is not None:
            request["base_height_command"] = float(base_height_command)
        if navigate_cmd is not None:
            request["navigate_cmd"] = navigate_cmd

        try:
            result = arm_controller.command_pose(request)
        except Exception as exc:
            result = {"ok": False, "error": f"Wave stage '{stage_name}' failed: {exc}"}

        stages.append(
            {
                "name": stage_name,
                "ok": bool(result.get("ok")),
                "detail": f"Moved the {active_arm} wrist through {stage_name.replace('_', ' ')}.",
                "result": result,
            }
        )

        if not result.get("ok"):
            return {
                "ok": False,
                "active_arm": active_arm,
                "frame": frame,
                "stages": stages,
                "error": result.get("error", f"Wave stage '{stage_name}' failed."),
            }

        _last_arm_cmd = result
        _sleep_if_needed(float(result.get("move_time_s", 0.0)) + settle_time_s)

    return {
        "ok": True,
        "active_arm": active_arm,
        "frame": frame,
        "cycles": cycles,
        "hand_required": False,
        "stages": stages,
        "message": f"Waved with the {active_arm} arm using arm IK only.",
    }


def publish_key(key: str):
    msg = String()
    msg.data = key
    key_pub.publish(msg)


def _cancel_sim_anchor_release() -> bool:
    global _sim_anchor_release_timer

    with _sim_anchor_release_lock:
        if _sim_anchor_release_timer is None:
            return False
        _sim_anchor_release_timer.cancel()
        _sim_anchor_release_timer = None
    return True


def _release_sim_anchor(*, reason: str, settle_s: float = 0.0) -> bool:
    global _sim_anchor_enabled

    if not _sim_mode or not _sim_anchor_enabled:
        return False

    publish_key("9")
    _sim_anchor_enabled = False
    print(f"[BRIDGE] Released sim anchor ({reason})")
    if settle_s > 0.0:
        time.sleep(settle_s)
    return True


def _schedule_sim_anchor_release(*, delay_s: float, reason: str) -> bool:
    global _sim_anchor_release_timer

    if not _sim_mode or not _sim_anchor_enabled:
        return False

    def _release_from_timer():
        global _sim_anchor_release_timer
        try:
            _release_sim_anchor(reason=reason)
        finally:
            with _sim_anchor_release_lock:
                _sim_anchor_release_timer = None

    with _sim_anchor_release_lock:
        if _sim_anchor_release_timer is not None:
            _sim_anchor_release_timer.cancel()
        timer = threading.Timer(max(0.0, delay_s), _release_from_timer)
        timer.daemon = True
        _sim_anchor_release_timer = timer
        timer.start()

    print(f"[BRIDGE] Scheduled sim anchor release in {delay_s:.2f}s ({reason})")
    return True


def _activate_policy():
    publish_key("]")

    if not (_sim_mode and _sim_anchor_enabled):
        return

    if _sim_anchor_release_mode == "activate":
        _schedule_sim_anchor_release(
            delay_s=_sim_anchor_release_delay_s,
            reason="activation delay elapsed",
        )


def _set_velocity(vx: float, vy: float, vyaw: float):
    """Set locomotion velocity directly on the WBC policy (no quantization)."""
    if (
        _sim_mode
        and _sim_anchor_enabled
        and _sim_anchor_release_mode == "move"
        and (abs(vx) > 1e-3 or abs(vy) > 1e-3 or abs(vyaw) > 1e-3)
    ):
        _release_sim_anchor(reason="first locomotion command", settle_s=0.1)

    lb = _wbc_policy.lower_body_policy
    lb.cmd[0] = vx
    lb.cmd[1] = vy
    lb.cmd[2] = vyaw


def _poll_runtime_topics():
    global _latest_env_state, _latest_policy_status, _latest_joint_safety

    if _state_sub is not None:
        msg = _state_sub.get_msg()
        if msg is not None:
            _latest_env_state = msg

    if _policy_status_sub is not None:
        msg = _policy_status_sub.get_msg()
        if msg is not None:
            _latest_policy_status = msg

    if _joint_safety_sub is not None:
        msg = _joint_safety_sub.get_msg()
        if msg is not None:
            _latest_joint_safety = msg


def _get_sim_camera_client() -> SimCameraClient:
    global _sim_camera_client

    with _sim_camera_lock:
        if _sim_camera_client is None:
            host = os.environ.get("SIM_CAMERA_HOST", "127.0.0.1")
            port = int(os.environ.get("SIM_CAMERA_PORT", "5555"))
            _sim_camera_client = SimCameraClient(host=host, port=port)
        return _sim_camera_client


def _pose7_to_dict(pose7: np.ndarray, *, frame: str) -> dict:
    quat_xyzw = np.asarray([pose7[4], pose7[5], pose7[6], pose7[3]], dtype=np.float64)
    rotation = R.from_quat(quat_xyzw)
    roll, pitch, yaw = rotation.as_euler("xyz")
    return {
        "x": float(pose7[0]),
        "y": float(pose7[1]),
        "z": float(pose7[2]),
        "roll": float(roll),
        "pitch": float(pitch),
        "yaw": float(yaw),
        "frame": frame,
    }


def _pose2d_to_dict(values: np.ndarray, *, frame: str) -> dict:
    return {
        "x": float(values[0]),
        "y": float(values[1]),
        "yaw": float(values[2]),
        "frame": frame,
    }


def _pose7_relative_to_base(pose7_world: np.ndarray, base_pose7_world: np.ndarray) -> np.ndarray:
    obj_pos = np.asarray(pose7_world[:3], dtype=np.float64)
    obj_rot = R.from_quat([pose7_world[4], pose7_world[5], pose7_world[6], pose7_world[3]])

    base_pos = np.asarray(base_pose7_world[:3], dtype=np.float64)
    base_rot = R.from_quat(
        [base_pose7_world[4], base_pose7_world[5], base_pose7_world[6], base_pose7_world[3]]
    )

    rel_pos = base_rot.inv().apply(obj_pos - base_pos)
    rel_rot = base_rot.inv() * obj_rot
    quat_xyzw = rel_rot.as_quat()
    return np.asarray(
        [rel_pos[0], rel_pos[1], rel_pos[2], quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
        dtype=np.float64,
    )


def _format_sim_scene(state: dict | None) -> dict | None:
    if not state:
        return None

    raw_scene = state.get("sim_scene")
    if not isinstance(raw_scene, dict):
        return None

    base_pose = state.get("floating_base_pose")
    base_pose7 = None
    if base_pose is not None:
        base_pose7 = np.asarray(base_pose, dtype=np.float64).reshape(-1)
        if base_pose7.size < 7:
            base_pose7 = None

    wrist_poses = {}
    raw_wrist_pose = state.get("wrist_pose")
    if raw_wrist_pose is not None:
        wrist_pose7 = np.asarray(raw_wrist_pose, dtype=np.float64).reshape(-1)
        if wrist_pose7.size >= 14:
            wrist_poses["left"] = _pose7_to_dict(wrist_pose7[:7], frame="base_link")
            wrist_poses["right"] = _pose7_to_dict(wrist_pose7[7:14], frame="base_link")

    formatted = {
        "workspace_name": raw_scene.get("workspace_name"),
        "workspace_type": raw_scene.get("workspace_type"),
        "base_pose": _pose7_to_dict(base_pose7, frame="map") if base_pose7 is not None else None,
        "wrist_poses": wrist_poses,
        "objects": [],
        "landmarks": [],
        "cameras": {},
    }

    objects = raw_scene.get("objects", {})
    if isinstance(objects, dict):
        for object_id, item in objects.items():
            pose = item.get("pose")
            if pose is None:
                continue
            pose7 = np.asarray(pose, dtype=np.float64).reshape(-1)
            if pose7.size < 7:
                continue

            formatted_item = {
                "object_id": object_id,
                "label": item.get("label"),
                "color": item.get("color"),
                "support_surface": item.get("support_surface"),
                "pose_map": _pose7_to_dict(pose7, frame="map"),
            }
            if base_pose7 is not None:
                formatted_item["pose_base"] = _pose7_to_dict(
                    _pose7_relative_to_base(pose7, base_pose7), frame="base_link"
                )
            if item.get("surface_half_extents") is not None:
                formatted_item["surface_half_extents"] = (
                    np.asarray(item["surface_half_extents"], dtype=np.float64).reshape(-1).tolist()
                )
            if item.get("surface_height_m") is not None:
                formatted_item["surface_height_m"] = float(item["surface_height_m"])
            if item.get("radius_m") is not None:
                formatted_item["radius_m"] = float(item["radius_m"])
            formatted["objects"].append(formatted_item)

    landmarks = raw_scene.get("landmarks", {})
    if isinstance(landmarks, dict):
        for name, item in landmarks.items():
            pose = item.get("pose")
            if pose is None:
                continue
            pose2d = np.asarray(pose, dtype=np.float64).reshape(-1)
            if pose2d.size < 3:
                continue
            formatted["landmarks"].append(
                {
                    "name": name,
                    "category": item.get("category", "waypoint"),
                    "pose": _pose2d_to_dict(pose2d[:3], frame="map"),
                    "notes": item.get("notes", ""),
                }
            )

    cameras = raw_scene.get("cameras", {})
    if isinstance(cameras, dict):
        for name, item in cameras.items():
            pose = item.get("pose")
            pose_dict = None
            if pose is not None:
                pose7 = np.asarray(pose, dtype=np.float64).reshape(-1)
                if pose7.size >= 7:
                    pose_dict = _pose7_to_dict(pose7, frame="map")
            formatted["cameras"][name] = {
                "pose": pose_dict,
                "width": int(item.get("width", 0)),
                "height": int(item.get("height", 0)),
                "fovy_deg": float(item.get("fovy_deg", 0.0)),
            }

    return formatted


def _fallback_sim_scene(state: dict | None = None) -> dict:
    table_half_extents = [0.52, 0.62, 0.05]
    table_surface_height = 0.75
    table_center_x = 2.52
    table_center_y = 0.0
    table_landmark_x = table_center_x - table_half_extents[0] - 0.28
    base_pose = None
    base_pose7 = None
    wrist_poses = {}

    if state:
        raw_base_pose = state.get("floating_base_pose")
        if raw_base_pose is not None:
            base_pose7 = np.asarray(raw_base_pose, dtype=np.float64).reshape(-1)
            if base_pose7.size >= 7:
                base_pose = _pose7_to_dict(base_pose7[:7], frame="map")
            else:
                base_pose7 = None

        raw_wrist_pose = state.get("wrist_pose")
        if raw_wrist_pose is not None:
            wrist_pose7 = np.asarray(raw_wrist_pose, dtype=np.float64).reshape(-1)
            if wrist_pose7.size >= 14:
                wrist_poses["left"] = _pose7_to_dict(wrist_pose7[:7], frame="base_link")
                wrist_poses["right"] = _pose7_to_dict(wrist_pose7[7:14], frame="base_link")

    if base_pose is not None:
        base_yaw = float(base_pose["yaw"])
        head_pose = {
            "x": float(base_pose["x"]) + 0.06 * np.cos(base_yaw),
            "y": float(base_pose["y"]) + 0.06 * np.sin(base_yaw),
            "z": float(base_pose["z"]) + 0.45,
            "roll": 0.0,
            "pitch": -0.35,
            "yaw": base_yaw,
            "frame": "map",
        }
    else:
        head_pose = {
            "x": 0.06,
            "y": 0.0,
            "z": 1.35,
            "roll": 0.0,
            "pitch": -0.35,
            "yaw": 0.0,
            "frame": "map",
        }

    objects = [
        {
            "object_id": "table-main",
            "label": "table",
            "color": None,
            "support_surface": None,
            "pose_map": {
                "x": table_center_x,
                "y": table_center_y,
                "z": 0.4,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "frame": "map",
            },
            "surface_half_extents": table_half_extents,
            "surface_height_m": table_surface_height,
        },
        {
            "object_id": "apple-green-01",
            "label": "apple",
            "color": "green",
            "support_surface": "table",
            "pose_map": {
                "x": 2.14,
                "y": -0.12,
                "z": 0.79,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "frame": "map",
            },
            "radius_m": 0.04,
        },
    ]

    if base_pose7 is not None:
        for item in objects:
            pose_map = item.get("pose_map")
            if pose_map is None:
                continue
            pose7 = np.asarray(
                [
                    float(pose_map["x"]),
                    float(pose_map["y"]),
                    float(pose_map["z"]),
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )
            item["pose_base"] = _pose7_to_dict(_pose7_relative_to_base(pose7, base_pose7), frame="base_link")

    return {
        "workspace_name": "apple_tabletop",
        "workspace_type": "tabletop_pick",
        "base_pose": base_pose,
        "wrist_poses": wrist_poses,
        "objects": objects,
        "landmarks": [
            {
                "name": "table",
                "category": "support_surface",
                "pose": {
                    "x": table_landmark_x,
                    "y": table_center_y,
                    "yaw": 0.0,
                    "frame": "map",
                },
                "notes": "Fallback tabletop approach pose while live sim scene metadata is unavailable.",
            }
        ],
        "cameras": {
            "global_view": {
                "pose": {
                    "x": 4.410,
                    "y": -5.040,
                    "z": 3.860,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "frame": "map",
                },
                "width": 640,
                "height": 480,
                "fovy_deg": 45.0,
            },
            "head_view": {
                "pose": head_pose,
                "width": 640,
                "height": 480,
                "fovy_deg": 90.0,
            },
            "table_view": {
                "pose": {
                    "x": 1.55,
                    "y": -1.10,
                    "z": 1.10,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "frame": "map",
                },
                "width": 640,
                "height": 480,
                "fovy_deg": 50.0,
            },
        },
    }


def _select_sim_camera(scene: dict, requested_camera: str) -> tuple[str, dict]:
    cameras = scene.get("cameras", {})
    if requested_camera in cameras:
        return requested_camera, cameras[requested_camera]
    if cameras:
        selected_camera = next(iter(cameras))
        return selected_camera, cameras[selected_camera]
    return (
        requested_camera,
        {
            "pose": {"x": 0.05, "y": -1.10, "z": 1.10, "roll": 0.0, "pitch": 0.0, "yaw": 1.1, "frame": "map"},
            "width": 640,
            "height": 480,
            "fovy_deg": 50.0,
        },
    )


def _project_points(
    points_world: np.ndarray,
    *,
    camera_pos: np.ndarray,
    look_at: np.ndarray,
    width: int,
    height: int,
    fovy_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    forward = np.asarray(look_at, dtype=np.float64) - np.asarray(camera_pos, dtype=np.float64)
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 1e-6:
        raise RuntimeError("Synthetic sim camera cannot project points because the camera target is degenerate.")
    forward /= forward_norm

    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-6:
        right = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= right_norm
    up = np.cross(right, forward)
    up /= max(np.linalg.norm(up), 1e-6)

    rel = points_world - camera_pos[None, :]
    x_cam = rel @ right
    y_cam = rel @ up
    z_cam = rel @ forward

    focal = 0.5 * float(height) / np.tan(np.deg2rad(fovy_deg) * 0.5)
    safe_z = np.maximum(z_cam, 1e-6)
    pixels = np.stack(
        [
            0.5 * float(width) + focal * (x_cam / safe_z),
            0.5 * float(height) - focal * (y_cam / safe_z),
        ],
        axis=1,
    )
    return pixels, z_cam


def _render_synthetic_sim_capture(state: dict | None, requested_camera: str) -> tuple[str, bytes]:
    scene = _format_sim_scene(state) or _fallback_sim_scene(state)

    selected_camera, camera = _select_sim_camera(scene, requested_camera)
    width = max(1, int(camera.get("width", 640)))
    height = max(1, int(camera.get("height", 480)))
    fovy_deg = float(camera.get("fovy_deg", 50.0))

    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("Pillow is required to synthesize sim camera captures.") from exc

    camera_pose = camera.get("pose") or {"x": 0.05, "y": -1.10, "z": 1.10}
    camera_pos = np.asarray(
        [float(camera_pose["x"]), float(camera_pose["y"]), float(camera_pose["z"])], dtype=np.float64
    )

    objects = {item["object_id"]: item for item in scene.get("objects", [])}
    table = objects.get("table-main")
    apple = objects.get("apple-green-01")

    look_at = np.asarray([0.6, 0.0, 0.78], dtype=np.float64)
    if selected_camera == "head_view":
        yaw = float(camera_pose.get("yaw", 0.0))
        pitch = float(camera_pose.get("pitch", -0.35))
        forward = np.asarray(
            [
                np.cos(pitch) * np.cos(yaw),
                np.cos(pitch) * np.sin(yaw),
                np.sin(pitch),
            ],
            dtype=np.float64,
        )
        look_at = camera_pos + 3.0 * forward
    elif table and table.get("pose_map"):
        look_at = np.asarray(
            [
                float(table["pose_map"]["x"]),
                float(table["pose_map"]["y"]),
                float(table.get("surface_height_m", table["pose_map"]["z"])),
            ],
            dtype=np.float64,
        )

    image = Image.new("RGB", (width, height), (194, 216, 235))
    draw = ImageDraw.Draw(image, "RGBA")

    floor_points = np.asarray(
        [
            [-1.0, -1.8, 0.0],
            [4.4, -1.8, 0.0],
            [4.4, 1.8, 0.0],
            [-1.0, 1.8, 0.0],
        ],
        dtype=np.float64,
    )
    floor_pixels, floor_depth = _project_points(
        floor_points,
        camera_pos=camera_pos,
        look_at=look_at,
        width=width,
        height=height,
        fovy_deg=fovy_deg,
    )
    if np.all(floor_depth > 0.0):
        draw.polygon([tuple(point) for point in floor_pixels], fill=(132, 145, 122, 255))

    if table and table.get("pose_map"):
        table_pose = table["pose_map"]
        extents = table.get("surface_half_extents") or [0.52, 0.62, 0.05]
        surface_z = float(table.get("surface_height_m", table_pose["z"]))
        table_corners = np.asarray(
            [
                [float(table_pose["x"]) - float(extents[0]), float(table_pose["y"]) - float(extents[1]), surface_z],
                [float(table_pose["x"]) + float(extents[0]), float(table_pose["y"]) - float(extents[1]), surface_z],
                [float(table_pose["x"]) + float(extents[0]), float(table_pose["y"]) + float(extents[1]), surface_z],
                [float(table_pose["x"]) - float(extents[0]), float(table_pose["y"]) + float(extents[1]), surface_z],
            ],
            dtype=np.float64,
        )
        table_pixels, table_depth = _project_points(
            table_corners,
            camera_pos=camera_pos,
            look_at=look_at,
            width=width,
            height=height,
            fovy_deg=fovy_deg,
        )
        if np.all(table_depth > 0.0):
            draw.polygon([tuple(point) for point in table_pixels], fill=(143, 104, 74, 255))

    if apple and apple.get("pose_map"):
        apple_pose = apple["pose_map"]
        apple_center = np.asarray(
            [[float(apple_pose["x"]), float(apple_pose["y"]), float(apple_pose["z"])]], dtype=np.float64
        )
        apple_pixels, apple_depth = _project_points(
            apple_center,
            camera_pos=camera_pos,
            look_at=look_at,
            width=width,
            height=height,
            fovy_deg=fovy_deg,
        )
        if apple_depth[0] > 0.0:
            focal = 0.5 * float(height) / np.tan(np.deg2rad(fovy_deg) * 0.5)
            radius_px = max(
                6,
                int(
                    round(
                        focal
                        * float(apple.get("radius_m", 0.04))
                        / max(float(apple_depth[0]), 1e-3)
                    )
                ),
            )
            center_x, center_y = apple_pixels[0]
            draw.ellipse(
                [
                    center_x - radius_px,
                    center_y - radius_px,
                    center_x + radius_px,
                    center_y + radius_px,
                ],
                fill=(61, 184, 82, 255),
                outline=(29, 98, 42, 255),
                width=3,
            )

    png_buffer = io.BytesIO()
    image.save(png_buffer, format="PNG")
    return selected_camera, png_buffer.getvalue()


def _summarize_env_state(state: dict | None) -> dict | None:
    if state is None:
        return None

    summary = {}

    floating_base_pose = state.get("floating_base_pose")
    if floating_base_pose is not None:
        pose = np.asarray(floating_base_pose, dtype=np.float64).reshape(-1)
        if pose.size >= 7:
            yaw_deg = None
            try:
                yaw_deg = float(
                    np.rad2deg(R.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_euler("xyz")[2])
                )
            except Exception:
                yaw_deg = None
            summary["base_pose"] = {
                "x": float(pose[0]),
                "y": float(pose[1]),
                "z": float(pose[2]),
                "yaw_deg": yaw_deg,
            }

    floating_base_vel = state.get("floating_base_vel")
    if floating_base_vel is not None:
        vel = np.asarray(floating_base_vel, dtype=np.float64).reshape(-1)
        if vel.size >= 6:
            summary["base_velocity"] = {
                "vx": float(vel[0]),
                "vy": float(vel[1]),
                "vz": float(vel[2]),
                "yaw_rate": float(vel[5]),
            }

    navigate_command = state.get("navigate_command")
    if navigate_command is not None:
        summary["navigate_command"] = np.asarray(navigate_command, dtype=np.float64).reshape(-1).tolist()

    base_height_command = state.get("base_height_command")
    if base_height_command is not None:
        arr = np.asarray(base_height_command, dtype=np.float64).reshape(-1)
        if arr.size > 0:
            summary["base_height_command"] = float(arr[0])

    timestamps = state.get("timestamps")
    if isinstance(timestamps, dict):
        summary["timestamps"] = {
            key: float(value) if isinstance(value, (int, float)) else value
            for key, value in timestamps.items()
        }

    q = state.get("q")
    if q is not None:
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        summary["joint_count"] = int(q_arr.size)
        if q_arr.size >= 6:
            summary["joint_sample"] = q_arr[:6].tolist()

    sim_scene = _format_sim_scene(state)
    if sim_scene is not None:
        summary["sim_scene"] = {
            "workspace_name": sim_scene.get("workspace_name"),
            "object_ids": [item["object_id"] for item in sim_scene.get("objects", [])],
            "camera_names": list(sim_scene.get("cameras", {}).keys()),
            "landmark_names": [item["name"] for item in sim_scene.get("landmarks", [])],
        }

    return summary


def _read_body(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", 0))
    if length == 0:
        return {}
    return json.loads(handler.rfile.read(length))


def _respond(handler: BaseHTTPRequestHandler, code: int, body: dict):
    def _json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")

    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.end_headers()
    handler.wfile.write(json.dumps(body, default=_json_default).encode())


class BridgeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        global _last_cmd, _last_arm_cmd, _last_hand_cmd, _last_wave_cmd, _last_pick_sequence
        try:
            data = _read_body(self)
        except (json.JSONDecodeError, ValueError) as e:
            _respond(self, 400, {"error": f"Bad JSON: {e}"})
            return

        if self.path == "/move":
            vx = float(data.get("vx", 0.0))
            vy = float(data.get("vy", 0.0))
            vyaw = float(data.get("vyaw", 0.0))
            _set_velocity(vx, vy, vyaw)
            _last_cmd = {"vx": vx, "vy": vy, "vyaw": vyaw}
            print(f"[BRIDGE] MOVE vx={vx:.2f} vy={vy:.2f} vyaw={vyaw:.2f} (direct)")
            _respond(self, 200, {"ok": True, "vx": vx, "vy": vy, "vyaw": vyaw})

        elif self.path == "/stop":
            _set_velocity(0.0, 0.0, 0.0)
            _last_cmd = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            print("[BRIDGE] STOP (direct)")
            _respond(self, 200, {"ok": True, "stopped": True})

        elif self.path == "/activate":
            _activate_policy()
            print("[BRIDGE] ACTIVATE -> key=']' and release sim anchor if needed")
            _respond(
                self,
                200,
                {
                    "ok": True,
                    "activated": True,
                    "sim_anchor_enabled": _sim_anchor_enabled if _sim_mode else None,
                },
            )

        elif self.path == "/deactivate":
            _cancel_sim_anchor_release()
            publish_key("o")
            print("[BRIDGE] DEACTIVATE -> key='o'")
            _respond(self, 200, {"ok": True, "deactivated": True})

        elif self.path == "/key":
            key = data.get("key", "")
            if not key:
                _respond(self, 400, {"error": "Missing 'key' field"})
                return
            publish_key(key)
            print(f"[BRIDGE] KEY '{key}'")
            _respond(self, 200, {"ok": True, "key": key})

        elif self.path == "/arm/pose":
            if arm_controller is None:
                _respond(self, 503, {"ok": False, "error": "Arm IK controller is not ready yet."})
                return
            try:
                result = arm_controller.command_pose(data)
            except ValueError as exc:
                _respond(self, 400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                _respond(self, 500, {"ok": False, "error": f"Arm IK command failed: {exc}"})
                return
            _last_arm_cmd = result
            print(f"[BRIDGE] ARM active_arm={result['active_arm']} target_time={result['target_time']:.3f} frame={result['frame']}")
            _respond(self, 200, result)

        elif self.path == "/hand/command":
            if hand_controller is None:
                _respond(self, 503, {"ok": False, "error": "Hand controller is not ready yet."})
                return
            try:
                result = hand_controller.command(data)
            except ValueError as exc:
                _respond(self, 400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                _respond(self, 500, {"ok": False, "error": f"Hand command failed: {exc}"})
                return
            _last_hand_cmd = result
            print(f"[BRIDGE] HAND active_arm={result['active_arm']} posture={result['posture']}")
            _respond(self, 200, result)

        elif self.path == "/arm/wave":
            result = _execute_wave(data)
            if result.get("ok"):
                _last_wave_cmd = result
                print(
                    f"[BRIDGE] WAVE active_arm={result['active_arm']} cycles={result['cycles']}"
                )
                _respond(self, 200, result)
            else:
                _last_wave_cmd = result
                _respond(self, 400 if "error" in result else 500, result)

        elif self.path == "/manipulation/pick_sequence":
            result = _execute_pick_sequence(data)
            if result.get("ok"):
                _last_pick_sequence = result
                print(f"[BRIDGE] PICK active_arm={result['active_arm']} stages={len(result['stages'])}")
                _respond(self, 200, result)
            else:
                _last_pick_sequence = result
                _respond(self, 400 if "error" in result else 500, result)

        else:
            _respond(self, 404, {"error": f"Unknown endpoint: {self.path}"})

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/status":
            _poll_runtime_topics()
            actual_cmd = None
            if _wbc_policy is not None:
                try:
                    lb = _wbc_policy.lower_body_policy
                    actual_cmd = list(lb.cmd)
                except Exception:
                    pass
            _respond(
                self,
                200,
                {
                    "ok": True,
                    "last_cmd": _last_cmd,
                    "actual_cmd": actual_cmd,
                    "last_arm_cmd": _last_arm_cmd,
                    "last_hand_cmd": _last_hand_cmd,
                    "last_wave_cmd": _last_wave_cmd,
                    "last_pick_sequence": _last_pick_sequence,
                    "arm_endpoint_ready": arm_controller is not None,
                    "hand_endpoint_ready": hand_controller is not None,
                    "policy_connected": _wbc_policy is not None,
                    "policy_status": _latest_policy_status,
                    "joint_safety_status": _latest_joint_safety,
                    "sim_state_received": _latest_env_state is not None,
                    "sim_state": _summarize_env_state(_latest_env_state),
                    "sim_anchor_enabled": _sim_anchor_enabled if _sim_mode else None,
                },
            )
        elif path == "/sim/scene":
            _poll_runtime_topics()
            sim_scene = _format_sim_scene(_latest_env_state) or _fallback_sim_scene(_latest_env_state)
            _respond(self, 200, {"ok": True, "scene": sim_scene})
        elif path == "/sim/raw-capture":
            requested_camera = query.get("camera_name", [os.environ.get("SIM_CAPTURE_CAMERA", "table_view")])[0]
            timeout_s = float(query.get("timeout_s", ["1.5"])[0])
            capture_source = os.environ.get("SIM_CAPTURE_SOURCE", "synthetic").strip().lower()
            try:
                if capture_source == "stream":
                    selected_camera, png_bytes = _get_sim_camera_client().capture_png(
                        requested_camera, timeout_s=timeout_s
                    )
                else:
                    _poll_runtime_topics()
                    selected_camera, png_bytes = _render_synthetic_sim_capture(
                        _latest_env_state, requested_camera
                    )
            except Exception as exc:
                _respond(self, 503, {"ok": False, "error": str(exc), "camera_name": requested_camera})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("X-Camera-Name", selected_camera)
            self.send_header("Content-Length", str(len(png_bytes)))
            self.end_headers()
            self.wfile.write(png_bytes)
        else:
            _respond(self, 404, {"error": f"Unknown endpoint: {path}"})

    def log_message(self, format, *args):
        pass


def start_bridge_server(port: int):
    HTTPServer.allow_reuse_address = True
    server = HTTPServer(("0.0.0.0", port), BridgeHandler)
    print(f"[BRIDGE] HTTP server listening on 0.0.0.0:{port}", flush=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main():
    bridge_args = []
    loop_args = []
    if "--" in sys.argv:
        split_idx = sys.argv.index("--")
        bridge_args = sys.argv[1:split_idx]
        loop_args = sys.argv[split_idx + 1 :]
    else:
        bridge_args = sys.argv[1:]

    parser = argparse.ArgumentParser(description="Bridge + Control Loop launcher")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(bridge_args)

    if "--keyboard-dispatcher-type" not in loop_args:
        loop_args.extend(["--keyboard-dispatcher-type", "ros"])
        print("[BRIDGE] Auto-adding --keyboard-dispatcher-type ros", flush=True)

    rclpy.init()
    global _node, key_pub, arm_controller, hand_controller, _sim_mode, _sim_anchor_enabled
    _node = rclpy.create_node("bridge_server")
    key_pub = _node.create_publisher(String, KEYBOARD_INPUT_TOPIC, 10)
    spin_thread = threading.Thread(target=rclpy.spin, args=(_node,), daemon=True)
    spin_thread.start()
    print(f"[BRIDGE] ROS2 publisher ready on {KEYBOARD_INPUT_TOPIC}", flush=True)

    time.sleep(0.5)

    sys.argv = ["run_g1_control_loop.py"] + loop_args
    print(f"[BRIDGE] Launching control loop with args: {loop_args}", flush=True)

    # Monkey-patch the WBC policy factory to capture the policy reference.
    # This avoids modifying any GR00T code — we intercept the return value
    # of get_wbc_policy() before the control loop module is even imported.
    global _wbc_policy
    import decoupled_wbc.control.policy.wbc_policy_factory as _policy_factory
    _orig_get_wbc_policy = _policy_factory.get_wbc_policy

    def _intercepted_get_wbc_policy(*args, **kwargs):
        global _wbc_policy
        _wbc_policy = _orig_get_wbc_policy(*args, **kwargs)
        print("[BRIDGE] Captured WBC policy — direct velocity control ready", flush=True)
        return _wbc_policy

    _policy_factory.get_wbc_policy = _intercepted_get_wbc_policy

    import tyro
    from decoupled_wbc.control.envs.g1.sim.channel_init import init_channel_once
    from decoupled_wbc.control.main.constants import (
        JOINT_SAFETY_STATUS_TOPIC,
        LOWER_BODY_POLICY_STATUS_TOPIC,
        STATE_TOPIC_NAME,
    )
    from decoupled_wbc.control.main.teleop.configs.configs import ControlLoopConfig
    from decoupled_wbc.control.main.teleop.run_g1_control_loop import main as control_main
    from decoupled_wbc.control.utils.ros_utils import ROSMsgSubscriber

    config = tyro.cli(ControlLoopConfig)
    init_channel_once(config.load_wbc_yaml())
    _sim_mode = config.env_type == "sim"
    _sim_anchor_enabled = _sim_mode

    global _state_sub, _policy_status_sub, _joint_safety_sub
    _state_sub = ROSMsgSubscriber(STATE_TOPIC_NAME)
    _policy_status_sub = ROSMsgSubscriber(LOWER_BODY_POLICY_STATUS_TOPIC)
    _joint_safety_sub = ROSMsgSubscriber(JOINT_SAFETY_STATUS_TOPIC)
    print("[BRIDGE] Runtime state subscribers ready", flush=True)

    try:
        arm_controller = ArmIKController(config)
        print("[BRIDGE] Arm IK endpoint ready on /arm/pose", flush=True)
    except Exception as exc:
        arm_controller = None
        print(f"[BRIDGE] WARNING: failed to initialize arm IK controller: {exc}", flush=True)

    try:
        hand_controller = HandController(config)
        print("[BRIDGE] Hand endpoint ready on /hand/command", flush=True)
    except Exception as exc:
        hand_controller = None
        print(f"[BRIDGE] WARNING: failed to initialize hand controller: {exc}", flush=True)

    start_bridge_server(args.port)
    control_main(config)


if __name__ == "__main__":
    main()
