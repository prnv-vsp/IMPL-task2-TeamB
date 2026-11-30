# Tool meshes (from Yash's branch, `origin/Yash`, commit 310a79d)

| File | Source | Changes |
|---|---|---|
| `duster.stl` | `student_work_group_B/yash/meshes/tools/duster.stl` | none (mm) |
| `gripper_attachment.stl` | `student_work_group_B/yash/meshes/tools/gripper_attachment.stl` | none (mm) |
| `pen_with_attachment.stl` | `student_work_group_B/yash/meshes/tools/pen_with_attachment.stl` (`origin/Yash`, f23a1c6) | none (mm) |
| `d435_camera_mount.stl` | `documents/FrankaPanda_RealSenseD435_Camera_Mount.STL` | ASCII -> binary, vertices snapped to a 0.3 mm grid (MuJoCo allows max 200k faces; 296k -> 11k, shape unchanged at this scale) |

Placement (all from Yash's `urdf/fr3_pen_camera.urdf.xacro`, see `sim_robot.py`):
- attachment on each finger: `xyz="0 0.07866 -0.010" rpy="0 0 -pi/2"` in the finger frame
- camera mount on the hand: `xyz="0.063 0.030 0" rpy="0 0 pi"` (camera_side = +1)
- duster: handle end against the attachments' lip (hand z = 94.4 mm, measured from the mesh),
  pad face 40 mm further -> 31 mm below the hand TCP.
- pen (`--tool pen`, sim only): the cap's hexagonal face (STL z = 52 mm) rests against the same
  lip (hand z = 94.4 mm), STL flipped so the tip (STL z = -107 mm) points away from the hand
  -> tip 150 mm below the hand TCP; fingers at 10.6 mm on the 28 mm cap (Yash's URDF).

The Franka Hand itself (with moving fingers) comes from MuJoCo Menagerie
`franka_emika_panda/hand.xml` (same hand hardware as on the FR3), outside the repo.
