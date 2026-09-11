"""Post-process the MJCF-converted IGRIS-C USD:
  1) MJCF import left TWO ArticulationRootAPI prims (worldBody + base_link) — Isaac
     Lab needs exactly one. Keep it on the physical root body, drop the rest.
  2) The welded Left_Hand / Right_Hand bodies have density=0 visual geoms and no
     inertial -> negative mass. Give them a small explicit mass + inertia.

Edits are authored into the root layer and saved in place.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("usd")
parser.add_argument("--inspect-only", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from pxr import Usd, UsdPhysics, PhysxSchema, Gf  # noqa: E402

stage = Usd.Stage.Open(args.usd)
stage.SetEditTarget(stage.GetRootLayer())

art_roots = []
rigid_bodies = []
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        art_roots.append(prim.GetPath().pathString)
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rigid_bodies.append(prim.GetPath().pathString)

print("=== ArticulationRootAPI prims ===")
for p in art_roots:
    print("  ", p)
print(f"=== RigidBodyAPI prims: {len(rigid_bodies)} ===")
for p in rigid_bodies:
    print("  ", p)

if args.inspect_only:
    simulation_app.close()
    raise SystemExit

# --- 1) single articulation root: keep the one that is the real root rigid body
#        (has the free joint); drop stray roots (e.g. the empty MJCF `worldBody`). ---
if len(art_roots) > 1:
    body_roots = [p for p in art_roots if p in rigid_bodies]
    candidates = body_roots or art_roots
    keep = min(candidates, key=lambda s: s.count("/"))
    for p in art_roots:
        if p == keep:
            continue
        prim = stage.GetPrimAtPath(p)
        prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        print(f"removed ArticulationRootAPI from {p}")
    print(f"kept ArticulationRootAPI on {keep}")

# --- 2) fix welded-hand mass ---
for hand in ("Left_Hand", "Right_Hand"):
    matches = [p for p in rigid_bodies if p.endswith("/" + hand)]
    for p in matches:
        prim = stage.GetPrimAtPath(p)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(0.3)
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-3, 1e-3, 1e-3))
        print(f"set mass=0.3 on {p}")

# --- 3) contact-report API on every rigid body, so SONIC's `Robot/.*` contact
#        sensor finds bodies (the MJCF importer, unlike the URDF importer, did not
#        add it despite activate_contact_sensors=True on the spawn cfg). ---
for p in rigid_bodies:
    prim = stage.GetPrimAtPath(p)
    api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
    api.CreateThresholdAttr(0.0)
print(f"applied PhysxContactReportAPI to {len(rigid_bodies)} bodies")

stage.GetRootLayer().Save()
print("SAVED", args.usd)
simulation_app.close()
