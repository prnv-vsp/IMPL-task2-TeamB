"""Tests that run on a laptop (no robot).   python tests/test_all.py

Covers the parts that can break silently on the real robot: array layouts,
Jacobian vs. EE offset, plane fitting / calibration checks, zigzag coverage,
safety trips, and the clean-finish behaviour of the control loop.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "fake_pylibfranka"))

import config as C                                         # noqa: E402
from board import Board, fit_plane, frame_from_corners, save_yaml   # noqa: E402
from calibrate_manual import calibrate                     # noqa: E402
from control_loop import Safety, run                       # noqa: E402
from franka_robot import FrankaRobot, _as_J, _as_T         # noqa: E402
from impedance import CartesianImpedance                   # noqa: E402
from robot_interface import RobotState                     # noqa: E402
from trajectory import board_plan, zigzag_uv               # noqa: E402


def rot(axis, ang):
    from trajectory import _rotvec_to_R
    return _rotvec_to_R(np.asarray(axis, float) / np.linalg.norm(axis) * ang)


def test_transform_layouts():
    T = np.eye(4)
    T[:3, :3] = rot([1, 2, 3], 0.7)
    T[:3, 3] = [0.4, -0.3, 0.2]
    for x in (T.reshape(-1, order="F"), T.reshape(-1, order="C"), T, T.T):
        assert np.allclose(_as_T(x), T)
    J = np.arange(42.0).reshape(6, 7)
    for x in (J, J.T, J.reshape(-1, order="F")):
        assert np.allclose(_as_J(x), J)


def test_jacobian_matches_pose_with_ee_offset():
    """Through the real FrankaRobot code: J (incl. set_EE offset) == d(pose)/dq."""
    r = FrankaRobot("fake")
    s = r.read_once()
    q0, eps = s.q.copy(), 1e-6
    J_num = np.zeros((3, 7))
    for j in range(7):
        q = q0.copy()
        q[j] += eps
        r.robot._fake_set_q(q)
        J_num[:, j] = (r.read_once().ee_pos - s.ee_pos) / eps
    r.robot._fake_set_q(q0)
    assert np.allclose(J_num, s.jacobian[:3], atol=1e-4), np.abs(J_num - s.jacobian[:3]).max()


def test_board_roundtrip_and_yash_format():
    corners = np.array([[0.15, -0.55, -0.01], [0.6, -0.55, -0.01], [0.6, -0.25, -0.01], [0.15, -0.25, -0.01]])
    n, d, res = fit_plane(corners)
    n, d = (n, d) if n[2] > 0 else (-n, -d)
    T = frame_from_corners(corners, n)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "b.yaml"
        save_yaml(path, corners, n, d, res, T, "test")
        b = Board.load(path)
        assert np.allclose(b.T, T) and np.allclose(b.corners, corners)
        # Yash's file has no 'method' key; only T_base_drawing is required
        import yaml
        path2 = Path(tmp) / "yash.yaml"
        path2.write_text(yaml.safe_dump({"T_base_drawing": T.tolist(), "stamp": "x"}))
        assert np.allclose(Board.load(path2).T, T)
    assert np.allclose(b.to_board(corners[3]), [0, 0.3, 0], atol=1e-9)


def test_manual_calibration_tilted_board():
    rng = np.random.default_rng(0)
    R = rot([1, -1, 0], np.radians(4))                       # board tilted 4 deg
    origin = np.array([0.2, -0.5, 0.0])
    uv = np.array([[0, 0], [0.45, 0], [0.45, 0.3], [0, 0.3]])
    pts = np.array([origin + R @ [u, v, 0] for u, v in uv]) + rng.normal(0, 0.0003, (4, 3))
    axes = [-R[:, 2]] * 4                                     # pad flat: tool z into board
    n, d, res, T, msgs, _ = calibrate(pts, axes)
    assert np.degrees(np.arccos(n @ R[:, 2])) < 0.2
    assert not msgs, msgs
    # wrong corner order -> ERROR
    *_, msgs, _ = calibrate(pts[[0, 3, 2, 1]], axes)
    assert any(m.startswith("ERROR") for m in msgs)
    # pad not flat at one corner -> warning
    bad = list(axes)
    bad[2] = -rot([0, 1, 0], np.radians(6)) @ R[:, 2]
    *_, msgs, _ = calibrate(pts, bad)
    assert any("corner 2" in m for m in msgs)


def test_zigzag_covers_area():
    w = C.PAD_CONTACT_WIDTH
    pts = np.array(zigzag_uv(C.WIPE_U, C.WIPE_V, w, C.STRIPE_SPACING))
    vs = np.unique(np.round(pts[:, 1], 9))
    assert vs.min() - w / 2 <= C.WIPE_V[0] + 1e-9 and vs.max() + w / 2 >= C.WIPE_V[1] - 1e-9
    assert np.all(np.diff(vs) <= C.STRIPE_SPACING + 1e-9)           # overlapping stripes
    assert pts[:, 0].min() - w / 2 <= C.WIPE_U[0] + 1e-9


def _state(pos, f=0.0, R=None):
    R = np.diag([1, -1, -1]) if R is None else R
    return RobotState(q=np.zeros(7), dq=np.zeros(7), ee_pos=np.asarray(pos, float), ee_rot=R,
                      jacobian=np.zeros((6, 7)), tau_comp=np.zeros(7),
                      f_ext=np.array([0, 0, f]))


def test_safety_trips():
    b = Board.load(C.SIM_BOARD_YAML)
    R = np.diag([1.0, -1, -1])
    p_ok = b.to_base(0.2, 0.15, 0.0)
    assert Safety(b).check(_state(p_ok), p_ok, R) is None
    assert "below board" in Safety(b).check(_state(b.to_base(0.2, 0.15, -0.03)), p_ok, R)
    assert "outside wipe area" in Safety(b).check(_state(b.to_base(0.6, 0.15, 0.01)), p_ok, R)
    assert "tracking" in Safety(b).check(_state(p_ok + [0.2, 0, 0]), p_ok, R)
    s = Safety(b)
    for _ in range(200):                                    # sustained 40 N
        why = s.check(_state(p_ok, 40.0), p_ok, R)
    assert why and "force" in why
    s = Safety(b)
    assert s.check(_state(p_ok, 40.0), p_ok, R) is None     # a 1 ms spike alone doesn't trip
    p_air = b.to_base(0.2, 0.15, 0.04)                      # 4 cm up, asked to push -> stop
    assert "above the board" in Safety(b).check(_state(p_air), p_air, R, push=5.0)
    assert Safety(b).check(_state(p_ok), p_ok, R, push=5.0) is None


def test_loop_finishes_cleanly_on_error():
    r = FrankaRobot("fake")
    s0 = r.read_once()
    plan = board_plan(Board.load(C.SIM_BOARD_YAML), s0.ee_pos, s0.ee_rot, "hover")
    ctrl = CartesianImpedance(s0.q)
    calls = {"n": 0}
    orig = ctrl.compute

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 50:
            raise RuntimeError("simulated bug")
        return orig(*a, **k)
    ctrl.compute = boom
    log, reason = run(r, plan, ctrl, Board.load(C.SIM_BOARD_YAML))
    assert reason.startswith("ERROR") and r.active is None      # finish() was called
    assert len(log["t"]) == 49


def test_manual_calibration_script_end_to_end():
    """calibrate_manual.main(): prompts, sampling, stillness retry, save, --compare."""
    import builtins
    import calibrate_manual as cm
    b = Board.load(C.SIM_BOARD_YAML)
    offset = 0.002                                         # touched board is 2 mm higher
    corners = [b.to_base(u, v, offset) for u, v in [(0, 0), (0.45, 0), (0.45, 0.3), (0, 0.3)]]
    R_down = b.tool_rotation(np.diag([1.0, -1, -1]))
    script = {"corner": 0, "shaky": True}

    def fake_read_once(self):
        p = corners[script["corner"]].copy()
        if script["shaky"] and script["corner"] == 1:      # first try at corner 1: moving
            p += np.random.default_rng().normal(0, 0.002, 3)
        return _state(p, R=R_down)

    def fake_input(prompt=""):
        if "Corner" in prompt:
            n = int(prompt.split("Corner ")[1][0])
            if n == 1 and script["corner"] == 1 and script.get("tried1"):
                script["shaky"] = False
            if n == 1:
                script["tried1"] = True
            script["corner"] = n
        return ""

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "manual.yaml"
        old = (builtins.input, FrankaRobot.read_once, sys.argv)
        builtins.input, FrankaRobot.read_once = fake_input, fake_read_once
        sys.argv = ["calibrate_manual.py", "--fake-robot", "--out", str(out),
                    "--compare", str(C.SIM_BOARD_YAML)]
        try:
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cm.main()
        finally:
            builtins.input, FrankaRobot.read_once, sys.argv = old
        text = buf.getvalue()
        m = Board.load(out)
        assert "hold still" in text                          # shaky sample was rejected
        assert abs(m.height(b.origin) + offset) < 1e-6      # sim board origin 2 mm below
        assert "-2.0 mm" in text or "+2.0 mm" in text, text[-600:]


def test_sim_tool_model():
    """Hand + attachments + duster: pad offset, grip, clearance of the parts above the board."""
    import mujoco
    from sim_robot import MuJoCoRobot
    from view_model import clearance, ik
    b = Board.load(C.SIM_BOARD_YAML)
    r = MuJoCoRobot(b)
    m, d = r.model, r.data
    ht, tcp = d.site_xpos[m.site("hand_tcp").id], d.site_xpos[m.site("tcp").id]
    z = d.site_xmat[m.site("hand_tcp").id].reshape(3, 3)[:, 2]
    assert np.allclose(tcp - ht, z * C.DUSTER_PAD_BELOW_TCP, atol=1e-9)
    for _ in range(500):                                     # gravity comp only: fingers hold
        r.send_torque(d.qfrc_bias[:7].copy())
    assert abs(r.gripper_width() - C.GRIP_WIDTH) < 5e-4, r.gripper_width()
    ik(m, d, "tcp", b.to_base(0.2, 0.15, 0.0), b.tool_rotation(np.diag([1.0, -1, -1])))
    mujoco.mj_forward(m, d)
    cl = clearance(m, d, b)
    assert abs(cl["duster_mesh"]) < 0.5, cl                  # pad face on the board
    assert min(cl["left_attachment"], cl["right_attachment"]) > 10, cl
    assert min(cl["camera_mount"], cl["d435"]) > 50, cl


def test_sim_pen_model():
    """Hand + attachments + pen: hexagonal face on the lip, tip offset, grip, clearance."""
    import mujoco
    from sim_robot import MuJoCoRobot
    from view_model import clearance, ik
    b = Board.load(C.SIM_BOARD_YAML)
    r = MuJoCoRobot(b, tool="pen")
    m, d = r.model, r.data
    ht, tcp = d.site_xpos[m.site("hand_tcp").id], d.site_xpos[m.site("tcp").id]
    R = d.site_xmat[m.site("hand_tcp").id].reshape(3, 3)
    assert np.allclose(tcp - ht, R[:, 2] * C.PEN_TIP_BELOW_TCP, atol=1e-9)
    g = m.geom("pen_mesh")                                   # mesh spans lip face .. tip
    a, n = m.mesh_vertadr[g.dataid[0]], m.mesh_vertnum[g.dataid[0]]
    z = ((d.geom_xpos[g.id] + m.mesh_vert[a:a + n] @ d.geom_xmat[g.id].reshape(3, 3).T) - ht) @ R[:, 2]
    assert abs(z.min() + C.HAND_TCP_FROM_FLANGE - C.PEN_CAP_END_FROM_FLANGE) < 1e-4, z.min()
    assert abs(z.max() - C.PEN_TIP_BELOW_TCP) < 1e-4, z.max()
    assert abs(r.gripper_width() - C.PEN_GRIP_WIDTH) < 5e-4, r.gripper_width()
    ik(m, d, "tcp", b.to_base(0.2, 0.15, 0.0), b.tool_rotation(np.diag([1.0, -1, -1])))
    mujoco.mj_forward(m, d)
    cl = clearance(m, d, b, "pen")
    assert abs(cl["pen_mesh"]) < 0.5, cl                     # tip on the board
    assert min(cl["left_attachment"], cl["right_attachment"], cl["camera_mount"], cl["d435"]) > 50, cl


def test_set_load_matches_sim_tool():
    """tool_load() (sent to the real robot) == duster + camera bodies in the sim, flange frame."""
    from franka_robot import tool_load
    from sim_robot import MuJoCoRobot
    r = MuJoCoRobot(Board.load(C.SIM_BOARD_YAML))
    m, d = r.model, r.data
    link7 = m.body("fr3_link7").id
    R7, p7 = d.xmat[link7].reshape(3, 3), d.xpos[link7]
    parts = ["duster"] + (["camera"] if C.CAMERA_ON_HAND else [])
    ms = np.array([m.body_mass[m.body(n).id] for n in parts])
    com_world = sum(mi * d.xipos[m.body(n).id] for mi, n in zip(ms, parts)) / ms.sum()
    com_flange = R7.T @ (com_world - p7) - [0, 0, 0.107]    # flange = link7 + 0.107 along z
    mass, com, _ = tool_load()
    assert abs(mass - ms.sum()) < 1e-9
    assert np.allclose(com, com_flange, atol=0.5e-3), (com, com_flange)


def test_gripper_script_fake():
    import contextlib
    import io
    import gripper
    old = sys.argv
    buf = io.StringIO()
    try:
        for action in ("open", "grasp"):
            sys.argv = ["gripper.py", "--fake-robot", action]
            with contextlib.redirect_stdout(buf):
                gripper.main()
    finally:
        sys.argv = old
    assert f"grasp {C.GRIP_WIDTH * 1000:.1f} mm" in buf.getvalue() and "duster held" in buf.getvalue(), buf.getvalue()


def test_wrist_camera_sees_markers():
    """Drive to the photo pose; all 4 ArUco markers must be found where K and T_base_camera say."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("SKIP  test_wrist_camera_sees_markers (no OpenCV)")
        return
    from run_camera import photo_plan
    from sim_camera import WristCamera, marker_check
    from sim_robot import MuJoCoRobot
    b = Board.load(C.SIM_BOARD_YAML)
    robot = MuJoCoRobot(b)
    cam = WristCamera(robot.model, robot.data)
    s0 = robot.read_state()
    plan, _ = photo_plan(b, cam, s0, C.CAM_LOOK_HEIGHT)
    _, reason = run(robot, plan, CartesianImpedance(s0.q), b)
    assert reason == "done", reason
    errors, _ = marker_check(cam.photo(robot.ink), b)
    assert sorted(errors) == [0, 1, 2, 3], errors
    assert max(errors.values()) < 2.0, errors              # px
    # ink on the board must show up in the photo, and go away when the ink does
    dark = lambda img: int((img.min(axis=2) < 80).sum())   # noqa: E731
    clean = dark(cam.photo(robot.ink).image)                      # markers only
    robot.scribble()
    inked = dark(cam.photo(robot.ink).image)
    robot.ink.clear()
    cleared = dark(cam.photo(robot.ink).image)
    cam.close()
    assert inked > clean + 5000, (clean, inked)
    assert abs(cleared - clean) < 50, (clean, cleared)


def test_wipe_removes_ink_only_where_pressed():
    """Small wipe: the ink inside is gone, a line just past the pad's reach is untouched."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("SKIP  test_wipe_removes_ink_only_where_pressed (no OpenCV)")
        return
    from sim_robot import MuJoCoRobot
    b = Board.load(C.SIM_BOARD_YAML)
    robot = MuJoCoRobot(b)
    U, V = (0.15, 0.25), (0.10, 0.16)
    robot.scribble(u_range=U, v_range=V, inset=0.01)
    outside = (U, (V[1] + 0.01, V[1] + 0.02))
    robot.ink.draw_lines([np.array([[U[0], V[1] + 0.015], [U[1], V[1] + 0.015]])])
    before_in, before_out = robot.ink_fraction(U, V), robot.ink_fraction(*outside)
    assert before_in > 0.05 and before_out > 0.1
    s0 = robot.read_state()
    plan = board_plan(b, s0.ee_pos, s0.ee_rot, "wipe", push=10.0, u_range=U, v_range=V)   # sim wipes ink > 2 N; default is 1 N now
    _, reason = run(robot, plan, CartesianImpedance(s0.q), b)
    assert reason == "done", reason
    assert robot.ink_fraction(U, V) < 0.01 * before_in, robot.ink_fraction(U, V)
    assert robot.ink_fraction(*outside) == before_out


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS  {name}")
            except Exception as e:                          # noqa: BLE001
                fails += 1
                print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)
