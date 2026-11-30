"""Board calibration with the wrist D435 and the 4 ArUco markers, in one shot. Port of Yash's calibration
(Yash: calibration/calibration_sim.py / calibration_real.py) without ROS:

    robot pose (pylibfranka) -> flange -> Franka Hand -> D435 mount -> colour optical frame   (fixed, from his URDF)
    camera -> marker centre (solvePnP per marker, median over the frames)
    4 centres in the base frame -> plane from the 4 triple planes -> drawing frame -> his YAML format

The arm is guided by hand to a "master view" (all 4 markers fully in view) and held still; nothing moves.
The YAML is the same file Pranav's control reads (T_base_drawing, marker_centres_base, plane, residuals).
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .board import MARKER_IDS

# The board calibration this PC uses: config/board_calibration.local.yaml, NOT tracked by git, so a "git pull" never
# overwrites or blocks it. config/board_calibration.yaml (tracked) is the team's standard (the lab calibration):
# taken over when there is no local file or the standard is newer (its stamp), and its eraser plane is added to a
# local file made from the same camera calibration that has none yet.
SHARED_CONFIG = Path(__file__).resolve().parents[1] / "config" / "board_calibration.yaml"
CONFIG = SHARED_CONFIG.with_name("board_calibration.local.yaml")
ERASER_KEYS = ("T_base_drawing_eraser", "touch_eraser")


def sync_from_shared(shared: Path = SHARED_CONFIG, local: Path = CONFIG) -> str:
    """Bring this PC's calibration to the team standard ONLY where that is safe; never lose a calibration:
      no local file                                   -> copy the standard
      the standard was SAVED (standard_saved_at) after this PC's file last changed -> take it (old file -> backup)
      the same camera calibration, the standard has an eraser plane, the local not -> add it
      anything else                                   -> keep this PC's calibration (it is newer)
    Returns what was done."""
    import shutil
    import yaml
    if not shared.exists():
        return "no standard"
    if not local.exists():
        shutil.copyfile(shared, local)
        return "copied the standard"
    s, l = yaml.safe_load(shared.read_text()) or {}, yaml.safe_load(local.read_text()) or {}
    saved = str(s.get("standard_saved_at", ""))
    changed = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(local.stat().st_mtime))
    if saved and saved > changed and saved != str(l.get("standard_saved_at", "")):
        backup = local.with_name(f"{local.stem}.{time.strftime('%Y%m%d-%H%M%S')}.bak.yaml")
        shutil.copyfile(local, backup)
        shutil.copyfile(shared, local)
        return f"took the team standard saved {saved} (the old one: {backup.name})"
    if str(s.get("stamp", "")) == str(l.get("stamp", "")) and ERASER_KEYS[0] in s and ERASER_KEYS[0] not in l:
        for k in ERASER_KEYS:
            l[k] = s[k]
        local.write_text(yaml.safe_dump(l, sort_keys=False))
        return "added the standard's eraser plane"
    return "kept the local calibration"


def save_as_standard(local: Path = CONFIG, shared: Path = SHARED_CONFIG) -> str:
    """This PC's calibration (board + pen / eraser planes + eraser length) -> the tracked standard
    config/board_calibration.yaml. Commit and push it; every checkout takes it on its next start (unless it changed
    its own calibration after this)."""
    import yaml
    data = yaml.safe_load(local.read_text()) or {}
    saved = time.strftime("%Y-%m-%d %H:%M:%S")
    data["standard_saved_at"] = saved
    text = ("# The team's standard board calibration (camera + touched planes), saved from the EraseBot UI "
            f"({saved}).\n# The UI works in config/board_calibration.local.yaml (not tracked) and takes this over when "
            "it was saved after\n# that file last changed. Make a new standard: Board -> Touch calibration -> "
            "Save as team standard.\n" + yaml.safe_dump(data, sort_keys=False))
    shared.write_text(text)
    local.write_text(yaml.safe_dump(data, sort_keys=False))          # this PC is on the standard now
    return saved


try:
    sync_from_shared()
except Exception:                                          # never stop the app over this
    pass
EDGE_MARGIN_PX = 15          # markers with a corner this close to the image edge are not trusted (Yash)
STILL_RAD = 0.002            # max joint change while the frames are taken


# ----------------------------------------------------------------------------- camera on the hand
def _rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx                                       # URDF convention


def _T(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def T_flange_hand() -> np.ndarray:
    """fr3_link8 (flange) -> fr3_hand: turned -45 deg about z (Franka's URDF)."""
    return _T(rpy=(0, 0, -np.pi / 4))


def T_hand_camera(side: int = 1) -> np.ndarray:
    """fr3_hand -> camera_color_optical_frame (z = viewing direction, x right, y down in the image).

    Yash's URDF: the D435 bottom screw frame at hand (+-0.0375, 0, 0.0419), rpy (0, -pi/2, pi or 0).
    Intel's _d435.urdf.xacro, nominal extrinsics: bottom screw -> camera_link (0.0106, 0.0175, 0.0125)
    (x = mount_from_center 0.0149 - glass_to_front 0.0001 - zero_depth_to_glass 0.0042),
    camera_link -> colour frame (0, 0.015, 0), colour frame -> optical frame rpy (-pi/2, 0, -pi/2).
    From CAD: expect a few mm until a hand-eye calibration replaces it.
    """
    screw = _T((0.0375 * side, 0, 0.0419), (0, -np.pi / 2, np.pi if side > 0 else 0.0))
    return screw @ _T((0.0106, 0.0175 + 0.015, 0.0125)) @ _T(rpy=(-np.pi / 2, 0, -np.pi / 2))


def _as_T(a) -> np.ndarray:
    a = np.asarray(a, float).ravel()
    T = a.reshape(4, 4, order="F")                            # libfranka: column-major
    return T if np.allclose(T[3], [0, 0, 0, 1], atol=1e-6) else a.reshape(4, 4)


def camera_pose(state, side: int = 1) -> np.ndarray:
    """Base -> camera optical frame from a pylibfranka RobotState (independent of the EE set in Desk)."""
    O_T_EE = _as_T(state.O_T_EE)
    F_T_EE = _as_T(state.F_T_EE)                              # flange -> EE as configured (Desk + set_EE)
    return O_T_EE @ np.linalg.inv(F_T_EE) @ T_flange_hand() @ T_hand_camera(side)


# ----------------------------------------------------------------------------- markers
def _detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)


def marker_centres_camera(image_rgb, K, dist, marker_size_m: float) -> dict[int, np.ndarray]:
    """{id: centre in the camera frame (m)} for the board markers fully in view (duplicates: the bigger one)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = _detector().detectMarkers(gray)
    h, w = gray.shape
    s = marker_size_m / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
    best: dict[int, tuple[float, np.ndarray]] = {}
    for c, i in zip(corners, [] if ids is None else ids.ravel()):
        uv = c.reshape(4, 2)
        if int(i) not in MARKER_IDS:
            continue
        if np.any(uv < EDGE_MARGIN_PX) or np.any(uv[:, 0] > w - EDGE_MARGIN_PX) or np.any(uv[:, 1] > h - EDGE_MARGIN_PX):
            continue
        side = float(np.linalg.norm(np.diff(np.vstack([uv, uv[:1]]), axis=0), axis=1).mean())
        ok, _, tvec = cv2.solvePnP(obj, uv.astype(float), np.asarray(K, float),
                                   None if dist is None else np.asarray(dist, float), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok and (int(i) not in best or side > best[int(i)][0]):
            best[int(i)] = (side, tvec.ravel())
    return {i: v for i, (_, v) in best.items()}


# ----------------------------------------------------------------------------- plane and frame (Yash's maths)
def fit_plane_triples(P: np.ndarray):
    """Plane through 4 points from their 4 triple planes: normals (made to point up, +z) combined by least squares
    (normalised mean), offset d by least squares over all points. Returns n, d, residuals, triples."""
    triples = []
    for t in itertools.combinations(range(len(P)), 3):
        a, b, c = P[list(t)]
        nt = np.cross(b - a, c - a)
        nt /= np.linalg.norm(nt)
        if nt[2] < 0:
            nt = -nt
        triples.append((t, nt, float(-nt @ a)))
    s = np.sum([nt for _, nt, _ in triples], axis=0)
    n = s / np.linalg.norm(s)
    d = float(-np.mean(P @ n))
    return n, d, P @ n + d, triples


def drawing_frame(P: np.ndarray, n, d):
    """Origin at marker 0 (projected on the plane), x towards marker 1, z = plane normal."""
    proj = P - np.outer(P @ n + d, n)
    x = proj[1] - proj[0]
    x -= n * (x @ n)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(n, x), n]
    T[:3, 3] = proj[0]
    return T, proj


@dataclass
class Calibration:
    T_base_drawing: np.ndarray
    centres_base: dict                  # id -> (3,) m
    n: np.ndarray
    d: float
    residuals_mm: list
    triples: list                       # (ids, normal, angle to the combined normal deg, 4th marker off it mm)
    frames_used: dict                   # id -> frames it was seen in
    q: list | None = None               # joints at the master view
    warnings: list = field(default_factory=list)

    @property
    def size_mm(self) -> tuple[float, float]:
        local = {i: (p - self.T_base_drawing[:3, 3]) @ self.T_base_drawing[:3, :3] for i, p in self.centres_base.items()}
        w = (local[1][0] + local[2][0] - local[0][0] - local[3][0]) / 2
        h = (local[3][1] + local[2][1] - local[0][1] - local[1][1]) / 2
        return float(w * 1000), float(h * 1000)

    def to_yaml_dict(self, method: str) -> dict:
        n, d = self.n, self.d
        a, b, c = -n[0] / n[2], -n[1] / n[2], -d / n[2]
        out = {
            "board": board_section(self.centres_base, n, d),
            "marker_centres_base": {int(i): [float(v) for v in p] for i, p in sorted(self.centres_base.items())},
            "plane_normal_form": {"n": [float(v) for v in n], "d": float(d), "equation": "n . p + d = 0",
                                  "method": method},
            "plane": {"a": float(a), "b": float(b), "c": float(c), "equation": "z = a*x + b*y + c"},
            "residuals_mm": [float(r) for r in self.residuals_mm],
            "triple_planes": [{"markers": [int(MARKER_IDS[k]) for k in t], "n": [float(v) for v in nt],
                               "d": float(-nt @ self.centres_base[MARKER_IDS[t[0]]]),
                               "angle_to_combined_deg": float(ang), "fourth_marker_off_mm": float(off)}
                              for t, nt, ang, off in self.triples],
            "T_base_drawing": [[float(v) for v in row] for row in self.T_base_drawing],
            "method": method,
            "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.q is not None:
            out["master_view_joints"] = [float(v) for v in self.q]
        return out


def board_section(centres_base: dict, n, d) -> dict:
    """Yash's "board" section (his tcp_calibration.py reads it): corners = marker centres projected onto the plane,
    edges 0 -> 1 -> 2 -> 3 -> 0 (vector, length, direction), normal (up, out of the board). Base frame, metres."""
    n = np.asarray(n, float)
    P = np.array([centres_base[i] for i in MARKER_IDS], float)
    proj = P - np.outer(P @ n + d, n)
    edges = []
    for k in range(len(MARKER_IDS)):
        a, b = proj[k], proj[(k + 1) % len(MARKER_IDS)]
        v = b - a
        edges.append({"from": int(MARKER_IDS[k]), "to": int(MARKER_IDS[(k + 1) % len(MARKER_IDS)]),
                      "length": float(np.linalg.norm(v)), "vector": [float(x) for x in v],
                      "direction": [float(x) for x in v / np.linalg.norm(v)]})
    return {"frame": "robot base, metres",
            "corners": {int(i): [float(v) for v in p] for i, p in zip(MARKER_IDS, proj)},
            "edges": edges, "normal": [float(v) for v in n],
            "note": "corners = marker centres projected onto the fitted plane; normal points up, out of the board"}


def add_board_section(path: Path = CONFIG) -> bool:
    """Add the "board" section to a calibration file that does not have it yet (same data, nothing re-measured)."""
    import yaml
    data = yaml.safe_load(Path(path).read_text())
    if "board" in data:
        return False
    mc = data["marker_centres_base"]
    centres = {i: np.asarray(mc[i] if i in mc else mc[str(i)], float) for i in MARKER_IDS}
    pn = data["plane_normal_form"]
    data = {"board": board_section(centres, pn["n"], pn["d"]), **data}
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False))
    return True


def calibrate(frames, T_base_camera: np.ndarray, marker_size_mm: float, q=None) -> Calibration:
    """frames: CameraFrames (with K) taken from one still pose; T_base_camera: base -> camera optical frame."""
    seen: dict[int, list] = {i: [] for i in MARKER_IDS}
    usable = [f for f in frames if f is not None and f.K is not None]
    if not usable:
        raise ValueError("No camera frames with intrinsics (needs the D435).")
    for f in usable:
        for i, p in marker_centres_camera(f.image, f.K, f.dist, marker_size_mm / 1000).items():
            seen[i].append(p)
    missing = [i for i in MARKER_IDS if len(seen[i]) < max(1, len(usable) // 2)]
    if missing:
        raise ValueError(f"Markers {missing} not reliably in view (markers cut by the image edge are ignored). "
                         "Guide the arm so the camera sees all 4 fully.")
    R, t = T_base_camera[:3, :3], T_base_camera[:3, 3]
    centres = {i: R @ np.median(seen[i], axis=0) + t for i in MARKER_IDS}
    P = np.array([centres[i] for i in MARKER_IDS])
    n, d, res, triples = fit_plane_triples(P)
    T, proj = drawing_frame(P, n, d)
    local = (proj - T[:3, 3]) @ T[:3, :3]
    warnings = []
    if local[3, 1] < 0:
        warnings.append("Marker 3 is on the -y side: the markers are not 0, 1, 2, 3 counter-clockwise seen from above.")
    if np.abs(res).max() > 0.003:
        warnings.append(f"A marker is {np.abs(res).max() * 1000:.1f} mm off the fitted plane (board not flat, "
                        "or a wrong marker size).")
    tri = []
    for tt, nt, dt in triples:
        other = [k for k in range(4) if k not in tt][0]
        tri.append((tt, nt, float(np.degrees(np.arccos(np.clip(nt @ n, -1, 1)))), float((P[other] @ nt + dt) * 1000)))
    return Calibration(T, centres, n, d, [float(r * 1000) for r in res], tri,
                       {i: len(seen[i]) for i in MARKER_IDS}, None if q is None else list(q), warnings)


def save(cal: Calibration, method: str, path: Path = CONFIG) -> Path:
    """Write a new camera calibration. The touched planes of the file it replaces (pen: "touch", eraser:
    "touch_eraser") are KEPT: they are planes in the robot base frame, independent of the camera; their drawing
    frames are recomputed on the new camera frame. (A first version dropped them: the lab PC lost its eraser plane
    and erased on the camera plane, 34 mm too low.) The old file is backed up first."""
    import shutil
    import yaml
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = cal.to_yaml_dict(method)
    if path.exists():
        old = yaml.safe_load(path.read_text()) or {}
        shutil.copyfile(path, path.with_name(f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}.bak.yaml"))
        keep_touched_planes(old, new)
    with open(path, "w") as f:
        yaml.safe_dump(new, f, sort_keys=False)
    return path


def keep_touched_planes(old: dict, new: dict) -> list[str]:
    """Carry the pen / eraser touched planes of `old` over to the new camera calibration `new` (in place)."""
    from .robot.touch import touched_frame
    kept = []
    T_cam = np.asarray(new["T_base_drawing"], float)
    stamp = str(new.get("stamp", ""))
    te = old.get("touch_eraser")
    if te and te.get("plane_normal_form"):
        n, d = te["plane_normal_form"]["n"], float(te["plane_normal_form"]["d"])
        new["T_base_drawing_eraser"] = touched_frame(T_cam, n, d).tolist()
        new["touch_eraser"] = {**te, "kept_over_camera_calibration": stamp}
        kept.append("eraser")
    tp = old.get("touch")
    if tp and tp.get("plane_normal_form"):
        n, d = tp["plane_normal_form"]["n"], float(tp["plane_normal_form"]["d"])
        mc = new["marker_centres_base"]
        centres = {i: np.asarray(mc[i] if i in mc else mc[str(i)], float) for i in (0, 1, 2, 3)}
        new["board"] = board_section(centres, n, d)
        new["T_base_drawing_camera"] = T_cam.tolist()
        new["T_base_drawing"] = touched_frame(T_cam, n, d).tolist()
        new["touch"] = {**tp, "kept_over_camera_calibration": stamp}
        kept.append("pen")
    return kept


# ----------------------------------------------------------------------------- on the robot
def run_on_robot(robot_state_reader, frame_reader, marker_size_mm: float, n_frames: int = 20) -> Calibration:
    """Read the pose, take n_frames, read the pose again (must not have moved), calibrate.

    robot_state_reader() -> pylibfranka RobotState; frame_reader() -> CameraFrame (D435).
    """
    s0 = robot_state_reader()
    frames = []
    for _ in range(n_frames):
        frames.append(frame_reader())
        time.sleep(0.05)
    s1 = robot_state_reader()
    q0, q1 = np.asarray(s0.q, float), np.asarray(s1.q, float)
    if np.abs(q1 - q0).max() > STILL_RAD:
        raise ValueError("The arm moved while the images were taken: hold it still and try again.")
    return calibrate(frames, camera_pose(s1), marker_size_mm, q=q1.tolist())
