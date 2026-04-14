#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import time
from tkinter import Label, PhotoImage, StringVar, Tk
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request


def _fetch_png(bridge_url: str, camera_name: str, timeout_s: float) -> tuple[bytes, str]:
    query = urllib_parse.urlencode({"camera_name": camera_name, "timeout_s": f"{timeout_s:.2f}"})
    url = f"{bridge_url.rstrip('/')}/sim/raw-capture?{query}"
    request = urllib_request.Request(url, method="GET")
    try:
        with urllib_request.urlopen(request, timeout=timeout_s + 0.5) as response:
            selected_camera = response.headers.get("X-Camera-Name", camera_name)
            return response.read(), selected_camera
    except urllib_error.HTTPError as exc:
        body = exc.read().decode() if exc.fp is not None else ""
        raise RuntimeError(body or str(exc)) from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(f"Failed to reach bridge at {bridge_url}: {exc.reason}") from exc


def _fetch_scene_summary(bridge_url: str, timeout_s: float) -> str:
    url = f"{bridge_url.rstrip('/')}/sim/scene"
    try:
        with urllib_request.urlopen(url, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode())
    except urllib_error.HTTPError as exc:
        body = exc.read().decode() if exc.fp is not None else ""
        raise RuntimeError(body or str(exc)) from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(f"Failed to fetch sim scene: {exc.reason}") from exc

    if not payload.get("ok"):
        raise RuntimeError(payload.get("error", "Bridge did not return a valid sim scene."))

    scene = payload.get("scene") or {}
    objects = scene.get("objects") or []
    object_summary = ", ".join(
        f"{item.get('label', '?')}:{item.get('object_id', '?')}" for item in objects
    ) or "none"
    return f"workspace={scene.get('workspace_name', '?')} | objects={object_summary}"


class SimCameraViewer:
    def __init__(self, bridge_url: str, camera_name: str, interval_ms: int, timeout_s: float):
        self.bridge_url = bridge_url.rstrip("/")
        self.camera_name = camera_name
        self.interval_ms = interval_ms
        self.timeout_s = timeout_s
        self.scene_refresh_every = max(1, int(round(1000 / max(interval_ms, 1))))
        self.refresh_count = 0
        self.scene_summary = "waiting for sim scene..."
        self.current_image: PhotoImage | None = None

        self.root = Tk()
        self.root.title(f"Sim Camera Viewer - {camera_name}")

        self.image_label = Label(
            self.root,
            text="Waiting for bridge image...\nStart the sim and bridge first.",
            padx=12,
            pady=12,
        )
        self.image_label.pack()

        self.status_var = StringVar(value="waiting for first frame...")
        self.status_label = Label(self.root, textvariable=self.status_var, anchor="w", justify="left")
        self.status_label.pack(fill="x", padx=8, pady=(0, 8))

        self.root.after(0, self._refresh)

    def _refresh(self) -> None:
        self.refresh_count += 1
        try:
            png_bytes, selected_camera = _fetch_png(
                bridge_url=self.bridge_url,
                camera_name=self.camera_name,
                timeout_s=self.timeout_s,
            )

            if self.refresh_count % self.scene_refresh_every == 0 or self.refresh_count == 1:
                try:
                    self.scene_summary = _fetch_scene_summary(self.bridge_url, self.timeout_s)
                except Exception as exc:
                    self.scene_summary = f"scene unavailable: {exc}"

            encoded = base64.b64encode(png_bytes).decode("ascii")
            self.current_image = PhotoImage(data=encoded)
            self.image_label.configure(image=self.current_image, text="")

            self.status_var.set(
                f"camera={selected_camera} | {self.scene_summary} | updated={time.strftime('%H:%M:%S')}"
            )
            self.root.title(f"Sim Camera Viewer - {selected_camera}")
        except Exception as exc:
            self.image_label.configure(image="", text="Waiting for bridge image...\nStart the sim and bridge first.")
            self.status_var.set(str(exc))
        finally:
            self.root.after(self.interval_ms, self._refresh)

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live viewer for the sim camera used by perception.")
    parser.add_argument("--bridge-url", default="http://127.0.0.1:8765")
    parser.add_argument("--camera-name", default="head_view")
    parser.add_argument("--interval-ms", type=int, default=250)
    parser.add_argument("--timeout-s", type=float, default=1.5)
    args = parser.parse_args()

    viewer = SimCameraViewer(
        bridge_url=args.bridge_url,
        camera_name=args.camera_name,
        interval_ms=max(50, args.interval_ms),
        timeout_s=max(0.2, args.timeout_s),
    )
    viewer.run()


if __name__ == "__main__":
    main()
