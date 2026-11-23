"""Pen stand calibration: where the 4 slots are, in the robot base frame.

Two methods give the same result ({slot: SlotPose}), so pick and place does not care which was used:

1. "teach":  the open gripper is guided around the pen adapter in a slot and the TCP pose is recorded.
             Only the slots in use need teaching (one pen: one slot).
2. "stand marker": an ArUco marker on the stand is seen by the wrist camera from above. Its pose in the base
             frame (camera pose x marker pose) plus the stand layout below gives all 4 slots.
3. "pen marker": the marker on top of the pen cap is seen from above; the grasp point is a known distance
             below it. Gives the slot the pen stands in. The same is used to find the eraser (marker on top).

Stand layout, in the marker's own frame (OpenCV ArUco convention: origin at the marker centre, x towards the
marker's right edge, y towards its top edge, z out of the marker towards the camera), millimetres:
    slot i centre = first_slot + (i - 1) * pitch * x_axis,   grasp point = slot centre + grasp_height * z
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

SLOTS = 4


@dataclass
class SlotPose:
    x: float              # base frame, metres: where the gripper closes on the adapter
    y: float
    z: float
    yaw: float            # rad about base z: gripper finger direction across the slot row

    def as_list(self) -> list[float]:
        return [self.x, self.y, self.z, self.yaw]


@dataclass
class StandLayout:
    marker_id: int = 6
    marker_size_mm: float = 30.0
    pitch_mm: float = 50.0                          # slot to slot (DrawBot stand: 50 mm)
    first_slot_mm: tuple[float, float] = (40.0, 0.0)  # slot 1 centre from the marker centre, along marker x / y
    grasp_height_mm: float = 60.0                   # grasp point above the marker surface

    def slot_offsets(self) -> np.ndarray:
        """4 x 3 grasp points in the marker frame (metres)."""
        x0, y0 = self.first_slot_mm
        return np.array([[(x0 + i * self.pitch_mm) / 1000, y0 / 1000, self.grasp_height_mm / 1000]
                         for i in range(SLOTS)])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["first_slot_mm"] = list(self.first_slot_mm)
        return d


def _yaw(direction) -> float:
    return float(np.arctan2(direction[1], direction[0]))


Slots = dict[int, SlotPose]       # slot number (1 to 4) -> grasp pose; only the slots that were calibrated


def slots_from_marker(T_base_marker, layout: StandLayout) -> Slots:
    """All 4 slot grasp poses from the stand marker's pose in the base frame."""
    T = np.asarray(T_base_marker, float)
    R, t = T[:3, :3], T[:3, 3]
    if R[2, 2] < 0.7:
        raise ValueError("The stand marker does not face up (tilted more than 45°): wrong marker or bad detection.")
    yaw = _yaw(R[:, 0])
    return {i: SlotPose(*(t + R @ p), yaw) for i, p in enumerate(layout.slot_offsets(), 1)}


def grasp_from_tool_marker(T_base_marker, grasp_below_marker_mm: float) -> SlotPose:
    """Grasp pose of a tool (pen or eraser) from the marker on its top: straight below the marker centre."""
    T = np.asarray(T_base_marker, float)
    R, t = T[:3, :3], T[:3, 3]
    if R[2, 2] < 0.7:
        raise ValueError("The tool marker does not face up (tilted more than 45°): is the tool standing upright?")
    return SlotPose(*(t - R[:, 2] * grasp_below_marker_mm / 1000), _yaw(R[:, 0]))


def grasp_from_camera(corners_px, marker_size_mm: float, grasp_below_marker_mm: float, K, T_base_camera,
                      dist=None) -> SlotPose:
    """Pen or eraser marker method end to end: detected corners + intrinsics + camera pose -> grasp pose."""
    T_cam_marker = marker_pose_in_camera(corners_px, marker_size_mm, K, dist)
    return grasp_from_tool_marker(np.asarray(T_base_camera, float) @ T_cam_marker, grasp_below_marker_mm)


def slots_from_taught(taught: dict) -> Slots:
    """Slot grasp poses from taught TCP poses: {slot: (x, y, z, yaw)}, one slot or more.

    Only the slots in use need teaching (one pen: one slot). yaw is the gripper's heading when it was taught;
    it may be None when 2 or more slots are taught, then the slot row direction is used.
    """
    if not taught:
        raise ValueError("Teach at least one slot.")
    bad = [k for k in taught if not 1 <= int(k) <= SLOTS]
    if bad:
        raise ValueError(f"Slots are numbered 1 to {SLOTS}, got {bad}.")
    keys = sorted(int(k) for k in taught)
    vals = {k: list(taught[k] if k in taught else taught[str(k)]) for k in keys}
    P = np.array([v[:3] for v in vals.values()], float)
    if len(keys) > 1 and np.linalg.norm(np.diff(P, axis=0), axis=1).min() < 0.01:
        raise ValueError("Two taught slots are less than 10 mm apart: a point was recorded twice?")
    row_yaw = _yaw(P[-1] - P[0]) if len(keys) > 1 else None
    out = {}
    for k, v in vals.items():
        yaw = v[3] if len(v) > 3 and v[3] is not None else row_yaw
        if yaw is None:
            raise ValueError("One taught slot needs the gripper's yaw from the robot pose.")
        out[k] = SlotPose(float(v[0]), float(v[1]), float(v[2]), float(yaw))
    return out


def check_slots(slots: Slots, pitch_mm: float = 50.0, tol_mm: float = 8.0) -> list[str]:
    """Plausibility warnings for 2 or more slots: spacing (per slot number), level, straight row."""
    keys = sorted(slots)
    if len(keys) < 2:
        return []
    P = np.array([[slots[k].x, slots[k].y, slots[k].z] for k in keys])
    warnings = []
    gaps = np.linalg.norm(np.diff(P, axis=0), axis=1) * 1000 / np.diff(keys)
    if np.any(np.abs(gaps - pitch_mm) > tol_mm):
        warnings.append("Slot spacing " + ", ".join(f"{g:.0f}" for g in gaps) + f" mm per slot (expected {pitch_mm:.0f}).")
    if np.ptp(P[:, 2]) * 1000 > tol_mm:
        warnings.append(f"The slots differ by {np.ptp(P[:, 2]) * 1000:.0f} mm in height.")
    d = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
    off = np.linalg.norm(np.cross(P - P[0], d), axis=1).max() * 1000
    if off > tol_mm:
        warnings.append(f"The slots are not in a straight row ({off:.0f} mm off).")
    return warnings


def slots_to_json(slots: Slots) -> dict:
    return {str(k): s.as_list() for k, s in sorted(slots.items())}


def slots_from_json(data) -> Slots:
    return {int(k): SlotPose(*map(float, v)) for k, v in (data or {}).items()}


def marker_pose_in_camera(corners_px, size_mm: float, K, dist=None) -> np.ndarray:
    """4x4 camera -> marker transform from the 4 detected corners (TL, TR, BR, BL), via solvePnP."""
    import cv2
    s = size_mm / 2000.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)   # TL, TR, BR, BL; x right, y up
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners_px, float).reshape(4, 2), np.asarray(K, float),
                                  None if dist is None else np.asarray(dist, float),
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise ValueError("solvePnP failed for the stand marker.")
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T


def slots_from_camera(corners_px, layout: StandLayout, K, T_base_camera, dist=None) -> Slots:
    """Marker method end to end: detected corners + intrinsics + camera pose -> slot grasp poses."""
    T_cam_marker = marker_pose_in_camera(corners_px, layout.marker_size_mm, K, dist)
    return slots_from_marker(np.asarray(T_base_camera, float) @ T_cam_marker, layout)
