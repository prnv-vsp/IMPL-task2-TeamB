# Yash: tool CAD, notes and viewers

The calibration code, robot model (URDF), meshes, simulation setup, marker sheet and fake robot that used to be
here are now in [`../../calibration/`](../../calibration/README.md) (the newer versions; this folder's copies were
removed when cleaning up main).

What is still here (only here):

| Part | Files |
|---|---|
| Tool CAD (STEP) | `cad/`: pen, pen + attachment, duster, gripper attachment, caps, spring, D435 mount; `cad/step_to_stl.py` -> `calibration/meshes/tools/` |
| Pen-mount study notes | `handoff.md` (case A vs. B reachability, machine setup, gotchas) |
| Franka camera-mount guide | `docs/Franka_Camera_Mount_Guide_R02241.pdf` |
| Live D435 view (real camera, no ROS) | `camera_view.py` |
| Robot model in RViz (ROS 2) | `launch/view_model.launch.py` (uses `calibration/urdf/`) |
