# Group B – Individual contributions

| Member | Area | Contribution |
|---|---|---|
| Yash | Calibration, CAD, hardware | Camera board calibration (ArUco markers + D435 + robot pose, board plane and frame); TCP touch-off calibration for the pen (`tcp_calibration.py`) and the duster (`tcp_calibration_duster.py`); CAD of the gripper attachments, pen holder, duster and camera mount; robot model (URDF); FR3 bring-up on the lab PC (real-time setup, first motions) |
| Wu | Occupancy map | Ink detection in the camera image (dark ink against the local board brightness) and the occupancy grid (ink bounding box tiled with eraser-sized cells); first eraser path (row sweeps); simulated wrist camera and board ink |
| Kai | Trajectory | Erase path planner: shortest visiting order through the dirty cells (exact Held–Karp up to 12 cells, nearest neighbour + 2-opt + Or-opt beyond), with test grids |
| Pranav | Impedance control, simulation | Cartesian impedance controller with push force along the board normal, 1 kHz control loop with safety checks, MuJoCo simulation of the FR3 with tools and board, fake robot interface for testing without hardware |
| Timo | UI, integration, motion on the robot | EraseBot Studio (web UI ported from the DrawBot assignment: drawing, erasing, board, station and robot modes) and the integration of all parts; real-robot execution (separate real-time process); position control with smooth corners and force control for pen and eraser; calibrations, gripper control, home pose and the automatic erase loop in the UI; selection of the faster erase path (row sweeps vs. Kai's planner) |

For the presentation, each member presents their own part.
