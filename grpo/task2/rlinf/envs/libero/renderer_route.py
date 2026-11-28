# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

LIBERO_RENDERER_ROUTE_ENV = "RLINF_LIBERO_RENDERER_ROUTE_FILE"
MESA_EGL_VENDOR = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
RENDERER_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "LIBGL_ALWAYS_SOFTWARE",
    "LP_NUM_THREADS",
    "MUJOCO_EGL_DEVICE_ID",
    "MUJOCO_GL",
    "PYOPENGL_PLATFORM",
    "__EGL_VENDOR_LIBRARY_FILENAMES",
)


def validate_renderer_route(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError("LIBERO renderer route must be a version-1 object")
    mode = value.get("mode")
    if mode not in {
        "assigned",
        "device",
        "device_map",
        "disabled",
        "osmesa",
        "software",
    }:
        raise ValueError(f"invalid LIBERO renderer route mode: {mode!r}")

    expected_keys = {"mode", "version"}
    route: dict[str, object] = {"mode": mode, "version": 1}
    if mode == "device":
        expected_keys.add("device_id")
        device_id = value.get("device_id")
        if not isinstance(device_id, str) or not device_id.isdigit():
            raise ValueError("device renderer route requires a numeric device_id")
        route["device_id"] = device_id
    if mode == "device_map":
        expected_keys.add("device_map")
        device_map = value.get("device_map")
        if not isinstance(device_map, dict) or not device_map:
            raise ValueError("device-map renderer route requires a nonempty device_map")
        if any(
            not isinstance(source, str)
            or not source.isdigit()
            or not isinstance(target, str)
            or not target.isdigit()
            for source, target in device_map.items()
        ):
            raise ValueError("device-map renderer route requires numeric device IDs")
        route["device_map"] = dict(
            sorted(device_map.items(), key=lambda item: int(item[0]))
        )
    if set(value) != expected_keys:
        raise ValueError(
            f"unexpected LIBERO renderer route fields: {sorted(set(value) - expected_keys)}"
        )
    return route


def load_renderer_route(path: str | Path) -> dict[str, object]:
    route_path = Path(path).resolve(strict=True)
    return validate_renderer_route(json.loads(route_path.read_text(encoding="utf-8")))


def routed_renderer_environment(
    environment: Mapping[str, str], route: object
) -> dict[str, str]:
    routed = dict(environment)
    validated = validate_renderer_route(route)
    mode = validated["mode"]
    if mode == "assigned":
        return routed
    if mode == "disabled":
        raise RuntimeError("LIBERO rendering is disabled on this compute-only node")
    if mode == "osmesa":
        routed.pop("CUDA_VISIBLE_DEVICES", None)
        routed.pop("MUJOCO_EGL_DEVICE_ID", None)
        routed.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
        routed.update(
            {
                "LIBGL_ALWAYS_SOFTWARE": "1",
                "LP_NUM_THREADS": "1",
                "MUJOCO_GL": "osmesa",
                "PYOPENGL_PLATFORM": "osmesa",
            }
        )
        return routed
    if mode in {"device", "device_map"}:
        visible_devices = [
            item.strip()
            for item in routed.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if item.strip()
        ]
        if not visible_devices:
            raise ValueError("device renderer route requires an assigned CUDA device")
        if mode == "device_map":
            if len(visible_devices) != 1:
                raise ValueError(
                    "device-map renderer route requires exactly one assigned CUDA device"
                )
            device_map = validated["device_map"]
            assert isinstance(device_map, dict)
            try:
                device_id = str(device_map[visible_devices[0]])
            except KeyError as exc:
                raise ValueError(
                    "device-map renderer route is missing the assigned CUDA device"
                ) from exc
        else:
            device_id = str(validated["device_id"])
        if device_id not in visible_devices:
            visible_devices.append(device_id)
        routed["CUDA_VISIBLE_DEVICES"] = ",".join(visible_devices)
        routed["MUJOCO_EGL_DEVICE_ID"] = device_id
        routed.pop("LIBGL_ALWAYS_SOFTWARE", None)
        routed.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
        return routed

    routed.pop("CUDA_VISIBLE_DEVICES", None)
    routed.pop("MUJOCO_EGL_DEVICE_ID", None)
    routed.update(
        {
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "__EGL_VENDOR_LIBRARY_FILENAMES": MESA_EGL_VENDOR,
        }
    )
    return routed
