#!/usr/bin/env python3
"""Convert the tool STEP files in cad/ to the STL meshes the URDF uses (meshes/tools/).

Needs gmsh (it bundles OpenCASCADE):   python3 -m venv ~/cadvenv && ~/cadvenv/bin/pip install gmsh
                                       ~/cadvenv/bin/python cad/step_to_stl.py
Units are kept (mm); the URDF scales the meshes by 0.001.
"""
import os
import gmsh

HERE = os.path.dirname(os.path.realpath(__file__))
OUT = os.path.join(HERE, '..', '..', '..', 'calibration', 'meshes', 'tools')     # the meshes the URDF uses
PARTS = {  # STEP file -> STL name
    'Gripper_attachment_FRE3.step': 'gripper_attachment.stl',
    'pen_with_attachment.step': 'pen_with_attachment.stl',
    'Duster_attachment.step': 'duster.stl',
}
MAX_EDGE_MM = 2.5          # coarse enough for RViz, fine enough to look round

os.makedirs(OUT, exist_ok=True)
gmsh.initialize()
gmsh.option.setNumber('General.Terminal', 0)
gmsh.option.setNumber('Mesh.MeshSizeMax', MAX_EDGE_MM)
gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 12)
gmsh.option.setNumber('Mesh.Binary', 1)
for step, stl in PARTS.items():
    gmsh.clear()
    gmsh.model.occ.importShapes(os.path.join(HERE, step))
    gmsh.model.occ.synchronize()
    gmsh.model.mesh.generate(2)
    gmsh.write(os.path.join(OUT, stl))
    print(f'{step} -> meshes/tools/{stl} ({os.path.getsize(os.path.join(OUT, stl)) // 1024} kB)')
gmsh.finalize()
