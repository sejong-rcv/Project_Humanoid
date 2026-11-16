"""Main checkout launch configuration; no robot, sensors, or real service starts."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from unittest.mock import patch

import yaml

from lerobot.robots.igris_c import act_catalog

OVERLAY = Path(__file__).resolve().parent
ROOT = OVERLAY.parents[2]
sys.path.insert(0, str(ROOT / "examples/igris"))
import run_act_web  # noqa: E402


POLICIES = (
    "pick_200_14d", "place_200_14d",
    "bucheon_last45_17d_best", "bucheon_last45_14d_best", "bigbox30_headcam_17d_best",
    "bigbox30_headcam_14d_best", "bigbox30_realsense_17d_best", "bigbox30_realsense_14d_best",
    "bucheon_ep50_chunk60_17d_best",
    "bucheon_ep50_chunk60_17d_e200", "bucheon_ep50_chunk60_17d_e100",
    "bucheon_ep50_chunk60_17d_e050", "bucheon_ep50_baseline_17d_best",
    "act_mix70_30_chunk30_bf16_17d_best",
    "bigbox_place_walk_best",
)


class MainCatalog(unittest.TestCase):
    def test_actual_catalog_loader_preserves_all_models_and_resolves_poses_in_main(self):
        with chdir(ROOT), patch.object(act_catalog, "MODEL_KEYS", (*act_catalog.MODEL_KEYS, "gains", "preload")):
            policies = act_catalog.load_catalog(OVERLAY / "main/catalog.yaml")
        self.assertEqual(tuple(policies), POLICIES)
        for policy in policies.values():
            cfg = policy["config"]
            run_act_web.resolve_asset_paths(cfg, ROOT)
            pose_path = Path(cfg["pregrasp_pose"])
            self.assertTrue(pose_path.is_relative_to(OVERLAY / "main/poses"))
            pose = json.loads(pose_path.read_text())
            self.assertEqual(pose["dataset_source"]["sample"], cfg["sample"])
            self.assertTrue(cfg["gains"])
            self.assertEqual(cfg["boundary_policy"], "project")
            self.assertEqual(cfg["max_tracking_error"], 0.3)

    def test_catalog_and_pose_assets_have_no_worktree_paths(self):
        catalog = yaml.safe_load((OVERLAY / "main/catalog.yaml").read_text())
        for relative in [catalog["control_config"], *(x["config"] for x in catalog["policies"].values())]:
            path = ROOT / relative
            self.assertTrue(path.is_file())
            self.assertTrue(path.is_relative_to(OVERLAY / "main"))
        for path in (OVERLAY / "main").rglob("*"):
            if path.is_file():
                self.assertNotIn("/worktrees/", path.read_text(), str(path))


class MainWrapper(unittest.TestCase):
    def test_service_passes_main_catalog_and_sensor_override_to_transient_unit(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "lerobot"
            overlay = root / "examples/igris/pick_place_web"
            overlay.mkdir(parents=True)
            shutil.copy2(OVERLAY / "service.sh", overlay / "service.sh")
            commands = base / "commands"
            commands.mkdir()
            systemctl = commands / "systemctl"
            systemctl.write_text(
                '#!/usr/bin/env bash\n[[ "$*" != *"is-active"* ]]\n'
            )
            systemctl.chmod(0o755)
            capture = base / "unit.json"
            code = (
                "import json,os,pathlib,sys; "
                "pathlib.Path(os.environ['CAPTURE_FILE']).write_text(json.dumps(sys.argv[1:]))"
            )
            systemd_run = commands / "systemd-run"
            systemd_run.write_text(
                "#!/usr/bin/env bash\nexec " + shlex.quote(sys.executable) + " -c " + shlex.quote(code) + ' "$@"\n'
            )
            systemd_run.chmod(0o755)
            sensor = base / "custom_sensor_install"
            env = os.environ | {
                "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                "IGRIS_RUNTIME_ROOT": str(base / "recordings"),
                "IGRIS_DDS_INTERFACE": "test-interface",
                "FIVE_SENSOR_MSGS_PREFIX": str(sensor),
                "CAPTURE_FILE": str(capture),
            }
            for key in ("IGRIS_RUNTIME_LEROBOT", "IGRIS_POLICY_CATALOG"):
                env.pop(key, None)
            subprocess.run(["bash", str(overlay / "service.sh"), "start"], env=env, check=True)
            argv = json.loads(capture.read_text())
            self.assertIn(f"--working-directory={root}", argv)
            self.assertIn(f"--setenv=IGRIS_POLICY_CATALOG={overlay}/main/catalog.yaml", argv)
            self.assertIn(f"--setenv=FIVE_SENSOR_MSGS_PREFIX={sensor}", argv)
            self.assertEqual(argv[-2:], ["bash", str(overlay / "serve.sh")])

    def test_serve_uses_its_checkout_and_unique_outputs_ignoring_legacy_pointer(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "lerobot"
            overlay = root / "examples/igris/pick_place_web"
            (overlay / "main").mkdir(parents=True)
            (overlay / "main/catalog.yaml").write_text("policies: {}\n")
            shutil.copy2(OVERLAY / "serve.sh", overlay / "serve.sh")
            runtime = base / "recordings"
            runtime.mkdir()
            (runtime / "active_catalog.txt").write_text("/home/rcv/worktrees/retired/catalog.yaml\n")
            ros2 = base / "ros2"
            ros2.mkdir()
            capture = base / "capture.json"
            code = (
                "import json,os,pathlib,sys; "
                "pathlib.Path(os.environ['CAPTURE_FILE']).write_text(json.dumps({"
                "'argv':sys.argv[1:],'cwd':os.getcwd(),"
                "'sensor_prefix':os.environ['FIVE_SENSOR_MSGS_PREFIX']}))"
            )
            (ros2 / "run.sh").write_text(
                "#!/usr/bin/env bash\nexec " + shlex.quote(sys.executable) + " -c " + shlex.quote(code) + ' "$@"\n'
            )
            env = os.environ | {"IGRIS_RUNTIME_ROOT": str(runtime), "CAPTURE_FILE": str(capture)}
            for key in ("IGRIS_RUNTIME_LEROBOT", "IGRIS_POLICY_CATALOG", "FIVE_SENSOR_MSGS_PREFIX"):
                env.pop(key, None)
            outputs = []
            for _ in range(2):
                subprocess.run(["bash", str(overlay / "serve.sh")], env=env, cwd=base, check=True)
                result = json.loads(capture.read_text())
                argv = result["argv"]
                self.assertEqual(result["cwd"], str(root))
                for key in ("--lerobot-root", "--asset-root"):
                    self.assertEqual(argv[argv.index(key) + 1], str(root))
                self.assertEqual(argv[argv.index("--catalog") + 1], str(overlay / "main/catalog.yaml"))
                self.assertNotIn("/worktrees/", result["sensor_prefix"])
                self.assertTrue(result["sensor_prefix"].endswith("install_igris6/five_sensor_msgs"))
                output = Path(argv[argv.index("--output-dir") + 1])
                self.assertEqual(output.parent, runtime / "runs")
                self.assertFalse(output.exists())
                self.assertNotIn("--init-pose-on-start", argv)
                outputs.append(output)
            self.assertNotEqual(*outputs)


if __name__ == "__main__":
    unittest.main()
