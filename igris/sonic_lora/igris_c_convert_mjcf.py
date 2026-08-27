"""Convert the IGRIS-C MJCF to USD for Isaac Lab (env_isaaclab_2.3.2).

The shipped IsaacLab convert_mjcf.py passes `merge_mesh`, which the installed
MjcfConverterCfg does not accept. This is a minimal converter using the fields
the installed version supports.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--self-collision", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import os  # noqa: E402

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.asset.importer.mjcf")

from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg  # noqa: E402

cfg = MjcfConverterCfg(
    asset_path=os.path.abspath(args.input),
    usd_dir=os.path.dirname(os.path.abspath(args.output)),
    usd_file_name=os.path.basename(args.output),
    fix_base=False,
    import_inertia_tensor=True,
    import_sites=True,
    self_collision=args.self_collision,
    make_instanceable=False,
    force_usd_conversion=True,
)
conv = MjcfConverter(cfg)
print("USD generated at:", conv.usd_path)
simulation_app.close()
