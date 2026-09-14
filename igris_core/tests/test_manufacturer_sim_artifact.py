from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools import fetch_manufacturer_sim as fetch_tool  # noqa: E402
from tools import package_manufacturer_sim as package_tool  # noqa: E402


def _archive_dependencies_available() -> bool:
    tar = shutil.which("tar")
    zstd = shutil.which("zstd")
    if tar is None or zstd is None:
        return False
    result = subprocess.run([tar, "--help"], check=False, capture_output=True, text=True)
    return result.returncode == 0 and "--zstd" in result.stdout


ARCHIVE_DEPENDENCIES_AVAILABLE = _archive_dependencies_available()


class ManufacturerSimulatorArtifactTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def make_source(self, *, readme: str = "License: MIT\n") -> Path:
        source = self.root / "manufacturer-sim"
        (source / "bin").mkdir(parents=True)
        (source / "models").mkdir()
        (source / "README.md").write_text(readme, encoding="utf-8")
        executable = source / "bin" / "simulator"
        executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        executable.chmod(0o755)
        (source / "models" / "robot.urdf").write_text(
            "<robot name=\"synthetic\"/>\n", encoding="utf-8"
        )
        return source

    def package(self, source: Path, archive: Path) -> dict:
        return package_tool.package(
            source,
            archive,
            version="v-test",
            sdk_version="sdk-test",
            simulator_version="sim-test",
            ubuntu="24.04",
            python="3.12",
            domain=0,
            namespace="synthetic_sim",
            timestep=0.001,
            seed=7,
        )

    def write_json_manifest(self, manifest: dict, name: str = "manifest.json") -> Path:
        path = self.root / name
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_archive_manifest_hash_and_sidecar_are_deterministic(self):
        source = self.make_source(
            readme="License: Proprietary\nRedistribution: explicitly authorized\n"
        )
        (self.root / "first").mkdir()
        (self.root / "second").mkdir()
        first_archive = self.root / "first" / "igris-manufacturer-sim-v-test.tar.zst"
        second_archive = self.root / "second" / "igris-manufacturer-sim-v-test.tar.zst"

        first = self.package(source, first_archive)
        os.utime(source / "README.md", (2_000_000_000, 2_000_000_000))
        second = self.package(source, second_archive)

        self.assertEqual(first, second)
        self.assertEqual(first_archive.read_bytes(), second_archive.read_bytes())
        expected_hash = hashlib.sha256(first_archive.read_bytes()).hexdigest()
        self.assertEqual(first["schema_version"], 1)
        self.assertEqual(first["artifact"], "igris-manufacturer-sim")
        self.assertEqual(first["sha256"], expected_hash)
        self.assertEqual(first["size_bytes"], first_archive.stat().st_size)
        self.assertEqual(first["platform"], {"ubuntu": "24.04", "python": "3.12"})
        self.assertEqual(first["endpoint"], {"domain": 0, "namespace": "synthetic_sim"})
        self.assertEqual(first["fixed_timestep_s"], 0.001)
        self.assertEqual(first["seed"], 7)
        first_sidecar = first_archive.with_name("igris-manufacturer-sim-v-test.sha256")
        second_sidecar = second_archive.with_name("igris-manufacturer-sim-v-test.sha256")
        self.assertEqual(first_sidecar.read_bytes(), second_sidecar.read_bytes())
        self.assertEqual(
            first_sidecar.read_text(encoding="ascii"),
            f"{expected_hash}  {first_archive.name}\n",
        )

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_excludes_caches_builds_and_raw_traces(self):
        source = self.make_source()
        excluded = {
            "__pycache__/cached.pyc": "cache",
            ".pytest_cache/state": "cache",
            "build/generated.bin": "build",
            "logs/raw.log": "log",
            "capture.mcap": "raw trace",
            "run.trace": "raw trace",
        }
        for relative, content in excluded.items():
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        archive = self.root / "igris-manufacturer-sim-v-test.tar.zst"
        manifest = self.package(source, archive)
        cache = fetch_tool.fetch(
            self.write_json_manifest(manifest), self.root / "cache", archive
        )

        self.assertTrue((cache / "README.md").is_file())
        self.assertTrue((cache / "bin" / "simulator").is_file())
        self.assertTrue((cache / "models" / "robot.urdf").is_file())
        for relative in excluded:
            self.assertFalse((cache / relative).exists(), relative)

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_missing_executable_model_and_license_are_rejected(self):
        cases = ("executable", "model", "license")
        for index, missing in enumerate(cases):
            with self.subTest(missing=missing):
                source = self.make_source()
                if missing == "executable":
                    (source / "bin" / "simulator").chmod(0o644)
                elif missing == "model":
                    (source / "models" / "robot.urdf").unlink()
                    (source / "models").rmdir()
                else:
                    (source / "README.md").write_text(
                        "Synthetic simulator with no sharing statement.\n", encoding="utf-8"
                    )
                archive = self.root / f"missing-{index}.tar.zst"
                with self.assertRaises(package_tool.ArtifactError):
                    self.package(source, archive)
                shutil.rmtree(source)

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_proprietary_and_unknown_redistribution_are_refused(self):
        notes = (
            "License: Proprietary\n",
            "License: Proprietary\nRedistribution: unknown\n",
            "Redistribution: not authorized\n",
        )
        for index, note in enumerate(notes):
            with self.subTest(note=note):
                source = self.make_source(readme=note)
                with self.assertRaisesRegex(
                    package_tool.ArtifactError, "redistribution|authority"
                ):
                    self.package(source, self.root / f"restricted-{index}.tar.zst")
                shutil.rmtree(source)

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_tamper_is_rejected_before_extraction(self):
        source = self.make_source()
        archive = self.root / "igris-manufacturer-sim-v-test.tar.zst"
        manifest = self.package(source, archive)
        manifest_path = self.write_json_manifest(manifest)
        tampered = bytearray(archive.read_bytes())
        tampered[-1] ^= 1
        archive.write_bytes(tampered)

        output_dir = self.root / "cache"
        with self.assertRaisesRegex(fetch_tool.ArtifactError, "SHA256"):
            fetch_tool.fetch(manifest_path, output_dir, archive)
        self.assertFalse((output_dir / "igris-manufacturer-sim-v-test").exists())

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_existing_cache_with_different_hash_is_refused(self):
        source = self.make_source()
        archive = self.root / "igris-manufacturer-sim-v-test.tar.zst"
        manifest = self.package(source, archive)
        output_dir = self.root / "cache"
        cache = output_dir / "igris-manufacturer-sim-v-test"
        cache.mkdir(parents=True)
        (cache / ".manufacturer-sim.sha256").write_text("0" * 64 + "\n")

        with self.assertRaisesRegex(fetch_tool.ArtifactError, "differs"):
            fetch_tool.fetch(self.write_json_manifest(manifest), output_dir, archive)

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_cli_error_logging_does_not_expose_manifest_secrets(self):
        source = self.make_source()
        archive = self.root / "igris-manufacturer-sim-v-test.tar.zst"
        manifest = self.package(source, archive)
        secret = "oauth-client-secret-should-never-appear"
        manifest["credentials"] = {"token": secret}
        manifest_path = self.write_json_manifest(manifest)
        with archive.open("ab") as stream:
            stream.write(b"tamper")
        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            exit_code = fetch_tool.main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--output-dir",
                    str(self.root / "cache"),
                    "--archive",
                    str(archive),
                ]
            )

        self.assertEqual(exit_code, 2)
        self.assertNotIn(secret, stdout.getvalue())
        self.assertNotIn(secret, stderr.getvalue())

    def test_missing_archive_dependencies_raise_clear_error(self):
        source = self.make_source()
        with mock.patch.object(package_tool.shutil, "which", return_value=None):
            with self.assertRaisesRegex(
                package_tool.DependencyError, "tar.*--zstd.*zstd"
            ):
                self.package(source, self.root / "dependency.tar.zst")
        with mock.patch.object(fetch_tool.shutil, "which", return_value=None):
            with self.assertRaisesRegex(
                fetch_tool.DependencyError, "tar.*--zstd.*zstd"
            ):
                fetch_tool._require_extract_dependencies()

    def test_checked_in_lock_records_blocked_publication_without_fake_drive_data(self):
        lock_path = REPOSITORY_ROOT / "igris_core" / "config" / "manufacturer_sim.lock.toml"
        lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))

        self.assertEqual(lock["local"]["artifact_status"], "not_packaged")
        self.assertEqual(lock["redistribution"]["sdk_license_metadata"], "Proprietary")
        self.assertEqual(
            lock["redistribution"]["authorization"], "unknown_not_authorized"
        )
        self.assertEqual(lock["publish"]["status"], "blocked")
        self.assertEqual(lock["publish"]["drive_file_id_status"], "unavailable")
        self.assertEqual(lock["publish"]["drive_url_status"], "unavailable")
        self.assertNotIn("drive_file_id", lock["publish"])
        self.assertNotIn("drive_url", lock["publish"])

    @unittest.skipUnless(
        ARCHIVE_DEPENDENCIES_AVAILABLE, "GNU tar --zstd and zstd are unavailable"
    )
    def test_fetch_requires_manual_archive_without_verified_url(self):
        source = self.make_source()
        archive = self.root / "igris-manufacturer-sim-v-test.tar.zst"
        manifest = self.package(source, archive)
        with self.assertRaisesRegex(fetch_tool.ArtifactError, "manually supplied"):
            fetch_tool.fetch(
                self.write_json_manifest(manifest), self.root / "cache", archive_path=None
            )


if __name__ == "__main__":
    unittest.main()
