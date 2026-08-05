#!/usr/bin/env python3
"""Back up and restore the Quest app's latest runtime calibration artifacts."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import NamedTuple, Optional


PACKAGE_NAME = "com.samples.passthroughcamera"
REMOTE_ROOT = f"/sdcard/Android/data/{PACKAGE_NAME}/files"
DEFAULT_BACKUP_ROOT = Path(__file__).parent
SCHEMA_VERSION = 1

TABLE_ROOT = "TableCalibrationCaptures"
TABLE_FILE = "T_VR_TableMarker.json"
ROBOT_MARKER_ROOT = "RobotMarkerCalibrationCaptures"
ROBOT_MARKER_FILE = "T_TableMarker_RobotMarker.json"
ROBOT_INPUT_ROOT = "RobotMarkerCalibrationInputs"
ROBOT_MOUNT_FILE = "T_RobotBase_RightEE.json"
ROBOT_PLACEMENT_ROOT = "RobotPlacementLogs"
PAIR_ORIGINAL_FILE = "T_VR_RobotBase.json"
PAIR_ADJUSTED_FILE = "T_VR_RobotBase_adjusted.json"
ROBOT_MARKER_ADJUSTMENT_ROOT = "robot-marker-adjustments"
ROBOT_MARKER_ADJUSTMENT_FILE = "T_RobotBaseOriginal_RobotBaseAdjusted.json"
UMI_ROOT = "UMICalibrationCaptures"
UMI_LEFT_FILE = "controller_marker_calibration_left_controller.json"
UMI_RIGHT_FILE = "controller_marker_calibration_right_controller.json"

SAFE_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
SAFE_ADB_SERIAL_PATTERN = re.compile(r"^[A-Za-z0-9._:-]+$")


class SyncError(RuntimeError):
    """Expected user, device, filesystem, or manifest error."""


class RemoteEntry(NamedTuple):
    path: str
    mtime: int
    size: int


def utc_now():
    return datetime.now(timezone.utc)


def safe_component(value, label="path component"):
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or not SAFE_COMPONENT_PATTERN.fullmatch(value)
    ):
        raise SyncError(f"unsafe {label}: {value!r}")
    return value


def safe_adb_serial(value):
    if (
        not isinstance(value, str)
        or not value
        or not SAFE_ADB_SERIAL_PATTERN.fullmatch(value)
    ):
        raise SyncError(f"unsafe ADB serial: {value!r}")
    return value


def safe_relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise SyncError(f"unsafe relative path: {value!r}")
    if value.startswith("/") or "//" in value:
        raise SyncError(f"unsafe relative path: {value!r}")
    raw_parts = value.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise SyncError(f"unsafe relative path: {value!r}")
    path = PurePosixPath(*raw_parts)
    if path.is_absolute():
        raise SyncError(f"unsafe relative path: {value!r}")
    return path


def relative_join(*parts):
    values = []
    for part in parts:
        if isinstance(part, PurePosixPath):
            values.extend(part.parts)
        else:
            values.append(str(part))
    return str(safe_relative_path("/".join(values)))


def remote_absolute(relative_path):
    return f"{REMOTE_ROOT}/{safe_relative_path(relative_path)}"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp_id(now=None):
    value = now or utc_now()
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S")


def unique_local_directory(root, prefix, now=None):
    safe_component(prefix, "backup prefix")
    root = Path(root).expanduser()
    base_name = f"{prefix}_{timestamp_id(now)}"
    candidate = root / base_name
    suffix = 1
    while candidate.exists():
        candidate = root / f"{base_name}_{suffix:02d}"
        suffix += 1
    return candidate


class AdbClient:
    def __init__(self, serial, adb_path="adb"):
        self.serial = safe_adb_serial(serial)
        self.adb_path = adb_path

    def run(self, *args, check=True):
        command = [self.adb_path, "-s", self.serial, *args]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as error:
            raise SyncError(f"adb executable not found: {self.adb_path}") from error
        if check and completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise SyncError(
                f"ADB command failed ({completed.returncode}): "
                f"{' '.join(command)}"
                + (f"\n{detail}" if detail else "")
            )
        return completed

    def shell(self, *args, check=True):
        return self.run("shell", *args, check=check)

    def exists(self, path):
        result = self.shell(
            "test",
            "-e",
            remote_absolute(path),
            check=False,
        )
        return result.returncode == 0

    def is_file(self, path):
        result = self.shell(
            "test",
            "-f",
            remote_absolute(path),
            check=False,
        )
        return result.returncode == 0

    def is_dir(self, path):
        result = self.shell(
            "test",
            "-d",
            remote_absolute(path),
            check=False,
        )
        return result.returncode == 0

    def list_dir(self, path):
        result = self.shell("ls", "-1A", remote_absolute(path))
        return sorted(
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip()
        )

    def find_files(self, root, file_name):
        safe_relative_path(root)
        safe_component(file_name, "file name")
        result = self.shell(
            "find",
            remote_absolute(root),
            "-type",
            "f",
            "-name",
            file_name,
        )
        prefix = REMOTE_ROOT + "/"
        paths = []
        for line in result.stdout.splitlines():
            absolute = line.strip()
            if not absolute:
                continue
            if not absolute.startswith(prefix):
                raise SyncError(f"ADB find returned path outside app root: {absolute}")
            relative = absolute[len(prefix):]
            paths.append(str(safe_relative_path(relative)))
        return sorted(paths)

    def stat(self, path):
        relative = str(safe_relative_path(path))
        result = self.shell(
            "stat",
            "-c",
            "%Y:%s",
            remote_absolute(relative),
        )
        value = result.stdout.strip().splitlines()[-1]
        try:
            mtime_text, size_text = value.split(":", 1)
            return RemoteEntry(relative, int(mtime_text), int(size_text))
        except (ValueError, IndexError) as error:
            raise SyncError(
                f"could not parse remote stat for {relative}: {value!r}"
            ) from error

    def pull(self, remote_path, local_path):
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self.run("pull", remote_absolute(remote_path), str(local_path))

    def mkdir(self, path):
        self.shell("mkdir", "-p", remote_absolute(path))

    def push(self, local_path, remote_path):
        self.run("push", str(Path(local_path)), remote_absolute(remote_path))
        self.shell("chmod", "660", remote_absolute(remote_path))

    def touch(self, path):
        self.shell("touch", remote_absolute(path))

    def force_stop(self, package):
        self.shell("am", "force-stop", package)


def select_device(requested_serial, adb_path="adb"):
    try:
        completed = subprocess.run(
            [adb_path, "devices"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as error:
        raise SyncError(f"adb executable not found: {adb_path}") from error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise SyncError(f"adb devices failed: {detail}")

    states = {}
    for line in completed.stdout.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2:
            states[fields[0]] = fields[1]

    authorized = sorted(
        serial for serial, state in states.items() if state == "device"
    )
    if requested_serial:
        if states.get(requested_serial) != "device":
            state = states.get(requested_serial, "not connected")
            raise SyncError(
                f"requested device is not authorized: "
                f"{requested_serial} ({state})"
            )
        return requested_serial
    if not authorized:
        other = ", ".join(f"{serial}={state}" for serial, state in states.items())
        raise SyncError(
            "no authorized ADB device found"
            + (f": {other}" if other else "")
        )
    if len(authorized) > 1:
        raise SyncError(
            "multiple authorized ADB devices found; use --serial: "
            + ", ".join(authorized)
        )
    return authorized[0]


def latest_usable_session(adb, root, required_file, label):
    if not adb.is_dir(root):
        raise SyncError(f"{label} root is missing: {root}")
    candidates = []
    for raw_name in adb.list_dir(root):
        session_id = safe_component(raw_name, f"{label} session ID")
        directory = relative_join(root, session_id)
        required_path = relative_join(directory, required_file)
        if not adb.is_dir(directory) or not adb.is_file(required_path):
            continue
        candidates.append((adb.stat(directory).mtime, session_id, required_path))
    if not candidates:
        raise SyncError(
            f"no usable {label} session contains {required_file}: {root}"
        )
    _, session_id, required_path = max(candidates)
    return session_id, required_path


def has_usable_session(adb, root, required_file):
    for raw_name in adb.list_dir(root):
        session_id = safe_component(raw_name, "session ID")
        directory = relative_join(root, session_id)
        required_path = relative_join(directory, required_file)
        if adb.is_dir(directory) and adb.is_file(required_path):
            return True
    return False


def latest_file(adb, root, file_name, label):
    paths = adb.find_files(root, file_name)
    if not paths:
        raise SyncError(f"no {label} file found under {root}: {file_name}")
    entries = [adb.stat(path) for path in paths]
    return max(entries, key=lambda entry: (entry.mtime, entry.path)).path


def artifact_entry(adb, path, role, profile=None):
    if not adb.is_file(path):
        raise SyncError(f"required artifact is missing: {path}")
    stat = adb.stat(path)
    entry = {
        "role": role,
        "remote_relative_path": stat.path,
        "mtime": stat.mtime,
        "size": stat.size,
    }
    if profile is not None:
        entry["profile"] = profile
    return entry


def discover_artifacts(adb):
    table_session_id, table_path = latest_usable_session(
        adb,
        TABLE_ROOT,
        TABLE_FILE,
        "TableCalibration",
    )

    if not adb.is_dir(ROBOT_MARKER_ROOT):
        raise SyncError(f"RobotMarker root is missing: {ROBOT_MARKER_ROOT}")
    profile_ids = []
    for raw_name in adb.list_dir(ROBOT_MARKER_ROOT):
        profile = safe_component(raw_name, "robot profile ID")
        profile_root = relative_join(ROBOT_MARKER_ROOT, profile)
        legacy_marker_path = relative_join(profile_root, ROBOT_MARKER_FILE)
        if (
            adb.is_dir(profile_root)
            and not adb.is_file(legacy_marker_path)
            and has_usable_session(adb, profile_root, ROBOT_MARKER_FILE)
        ):
            profile_ids.append(profile)
    if not profile_ids:
        raise SyncError("no robot profiles found on the device")

    files = [artifact_entry(adb, table_path, "table")]
    profiles = {}
    for profile in sorted(profile_ids):
        robot_root = relative_join(ROBOT_MARKER_ROOT, profile)
        robot_session_id, robot_path = latest_usable_session(
            adb,
            robot_root,
            ROBOT_MARKER_FILE,
            f"RobotMarkerCalibration/{profile}",
        )
        mount_path = relative_join(
            ROBOT_INPUT_ROOT,
            profile,
            ROBOT_MOUNT_FILE,
        )
        pair_root = relative_join(
            ROBOT_PLACEMENT_ROOT,
            profile,
            "pairs",
            table_session_id,
            robot_session_id,
        )
        pair_original = relative_join(pair_root, PAIR_ORIGINAL_FILE)
        pair_adjusted = relative_join(pair_root, PAIR_ADJUSTED_FILE)
        robot_marker_adjustment = relative_join(
            ROBOT_PLACEMENT_ROOT,
            profile,
            ROBOT_MARKER_ADJUSTMENT_ROOT,
            robot_session_id,
            ROBOT_MARKER_ADJUSTMENT_FILE,
        )

        files.append(artifact_entry(adb, robot_path, "robot_marker", profile))
        files.append(artifact_entry(adb, mount_path, "mount", profile))
        files.append(
            artifact_entry(adb, pair_original, "pair_original", profile)
        )
        if adb.is_file(pair_adjusted):
            files.append(
                artifact_entry(adb, pair_adjusted, "pair_adjusted", profile)
            )
        if adb.is_file(robot_marker_adjustment):
            files.append(
                artifact_entry(
                    adb,
                    robot_marker_adjustment,
                    "robot_marker_adjustment",
                    profile,
                )
            )
        profiles[profile] = {
            "robot_session_id": robot_session_id,
        }

    umi_left = latest_file(adb, UMI_ROOT, UMI_LEFT_FILE, "left UMI")
    umi_right = latest_file(adb, UMI_ROOT, UMI_RIGHT_FILE, "right UMI")
    files.append(artifact_entry(adb, umi_left, "umi_left"))
    files.append(artifact_entry(adb, umi_right, "umi_right"))

    return {
        "table_session_id": table_session_id,
        "profiles": profiles,
        "files": files,
    }


def pull_stable_file(adb, remote_path, local_path):
    before = adb.stat(remote_path)
    adb.pull(remote_path, local_path)
    after = adb.stat(remote_path)
    if before.mtime != after.mtime or before.size != after.size:
        raise SyncError(f"remote file changed during pull: {remote_path}")
    local_path = Path(local_path)
    local_size = local_path.stat().st_size
    if local_size != before.size:
        raise SyncError(
            f"pulled byte size mismatch for {remote_path}: "
            f"remote={before.size}, local={local_size}"
        )
    return {
        "mtime": before.mtime,
        "size": before.size,
        "sha256": sha256_file(local_path),
    }


def payload_relative_path(entry):
    role = entry["role"]
    if role in ("umi_left", "umi_right"):
        return relative_join(
            "payload",
            UMI_ROOT,
            "selected",
            PurePosixPath(entry["remote_relative_path"]).name,
        )
    return relative_join("payload", entry["remote_relative_path"])


def create_backup(adb, output_root, prefix="backup", now=None):
    now = now or utc_now()
    output_root = Path(output_root).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    backup_dir = unique_local_directory(output_root, prefix, now)
    backup_dir.mkdir()
    try:
        discovered = discover_artifacts(adb)
        manifest_files = []
        for source in discovered["files"]:
            payload_path = payload_relative_path(source)
            local_path = backup_dir.joinpath(
                *safe_relative_path(payload_path).parts
            )
            integrity = pull_stable_file(
                adb,
                source["remote_relative_path"],
                local_path,
            )
            manifest_entry = dict(source)
            manifest_entry.update(integrity)
            manifest_entry["payload_relative_path"] = payload_path
            manifest_files.append(manifest_entry)

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "package": PACKAGE_NAME,
            "device_serial": adb.serial,
            "created_utc": now.astimezone(timezone.utc).isoformat(),
            "backup_kind": prefix,
            "persistent_root": REMOTE_ROOT,
            "source": {
                "table_session_id": discovered["table_session_id"],
                "profiles": discovered["profiles"],
            },
            "files": manifest_files,
        }
        (backup_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        validate_manifest(backup_dir)
        return backup_dir
    except Exception:
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise


def _resolved_child(root, relative):
    root = Path(root).resolve()
    candidate = root.joinpath(*safe_relative_path(relative).parts).resolve()
    try:
        common = os.path.commonpath((str(root), str(candidate)))
    except ValueError as error:
        raise SyncError(f"payload path escapes backup: {relative}") from error
    if common != str(root):
        raise SyncError(f"payload path escapes backup: {relative}")
    return candidate


def validate_manifest(backup_dir):
    backup_dir = Path(backup_dir).expanduser()
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SyncError(f"manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SyncError(f"invalid manifest JSON: {manifest_path}: {error}") from error

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise SyncError(
            f"unsupported manifest schema: {manifest.get('schema_version')!r}"
        )
    if manifest.get("package") != PACKAGE_NAME:
        raise SyncError(f"manifest package mismatch: {manifest.get('package')!r}")
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise SyncError("manifest source is missing")
    table_session_id = safe_component(
        source.get("table_session_id"),
        "source Table session ID",
    )
    profiles = source.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise SyncError("manifest profiles are missing")

    expected = {
        ("table", None),
        ("umi_left", None),
        ("umi_right", None),
    }
    validated_profiles = {}
    for profile, profile_data in profiles.items():
        safe_component(profile, "manifest profile ID")
        if not isinstance(profile_data, dict):
            raise SyncError(f"invalid manifest profile data: {profile}")
        robot_session_id = safe_component(
            profile_data.get("robot_session_id"),
            f"{profile} RobotMarker session ID",
        )
        validated_profiles[profile] = robot_session_id
        expected.update({
            ("robot_marker", profile),
            ("mount", profile),
            ("pair_original", profile),
        })

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise SyncError("manifest files are missing")
    seen = set()
    allowed_roles = {
        "table",
        "umi_left",
        "umi_right",
        "robot_marker",
        "mount",
        "pair_original",
        "pair_adjusted",
        "robot_marker_adjustment",
    }
    for entry in files:
        if not isinstance(entry, dict):
            raise SyncError("manifest file entry must be an object")
        role = entry.get("role")
        profile = entry.get("profile")
        if role not in allowed_roles:
            raise SyncError(f"unknown manifest role: {role!r}")
        if profile is not None:
            safe_component(profile, "manifest file profile")
            if profile not in profiles:
                raise SyncError(f"manifest file uses unknown profile: {profile}")
        key = (role, profile)
        if key in seen:
            raise SyncError(f"duplicate manifest artifact: {key}")
        seen.add(key)

        safe_relative_path(entry.get("remote_relative_path"))
        payload_relative = str(
            safe_relative_path(entry.get("payload_relative_path"))
        )
        if not payload_relative.startswith("payload/"):
            raise SyncError(
                f"manifest payload is outside payload/: {payload_relative}"
            )
        payload = _resolved_child(backup_dir, payload_relative)
        if not payload.is_file():
            raise SyncError(f"payload file is missing: {payload}")
        try:
            expected_size = int(entry.get("size"))
        except (TypeError, ValueError) as error:
            raise SyncError(f"invalid payload size: {payload_relative}") from error
        if payload.stat().st_size != expected_size:
            raise SyncError(
                f"payload byte size mismatch: {payload_relative}"
            )
        actual_hash = sha256_file(payload)
        if actual_hash != entry.get("sha256"):
            raise SyncError(
                f"payload SHA-256 mismatch: {payload_relative}"
            )

    missing = expected - seen
    if missing:
        formatted = ", ".join(
            f"{role}/{profile}" if profile else role
            for role, profile in sorted(missing, key=str)
        )
        raise SyncError(f"manifest required artifacts are missing: {formatted}")

    manifest["_validated_table_session_id"] = table_session_id
    manifest["_validated_profiles"] = validated_profiles
    return manifest


def select_latest_backup(root):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise SyncError(f"backup root is missing: {root}")
    errors = []
    candidates = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and path.name.startswith("backup_")
        ),
        key=lambda path: path.name,
        reverse=True,
    )
    for candidate in candidates:
        try:
            validate_manifest(candidate)
            return candidate
        except SyncError as error:
            errors.append(f"{candidate.name}: {error}")
    detail = "\n".join(errors)
    raise SyncError(
        f"no valid backup_* directory found under {root}"
        + (f"\n{detail}" if detail else "")
    )


def choose_restore_session_id(adb, profile_ids, now=None):
    base = timestamp_id(now)
    suffix = 0
    while suffix < 1000:
        session_id = base if suffix == 0 else f"{base}_{suffix:02d}"
        paths = [
            relative_join(TABLE_ROOT, session_id),
            relative_join(UMI_ROOT, session_id),
        ]
        for profile in profile_ids:
            paths.append(
                relative_join(ROBOT_MARKER_ROOT, profile, session_id)
            )
            paths.append(
                relative_join(
                    ROBOT_PLACEMENT_ROOT,
                    profile,
                    "pairs",
                    session_id,
                    session_id,
                )
            )
            paths.append(
                relative_join(
                    ROBOT_PLACEMENT_ROOT,
                    profile,
                    ROBOT_MARKER_ADJUSTMENT_ROOT,
                    session_id,
                )
            )
        if not any(adb.exists(path) for path in paths):
            return session_id
        suffix += 1
    raise SyncError(f"could not allocate restore session ID for {base}")


def _manifest_file_map(manifest):
    return {
        (entry["role"], entry.get("profile")): entry
        for entry in manifest["files"]
    }


def _restore_destination(role, profile, session_id):
    if role == "table":
        return relative_join(TABLE_ROOT, session_id, TABLE_FILE)
    if role == "umi_left":
        return relative_join(UMI_ROOT, session_id, UMI_LEFT_FILE)
    if role == "umi_right":
        return relative_join(UMI_ROOT, session_id, UMI_RIGHT_FILE)
    if role == "robot_marker":
        return relative_join(
            ROBOT_MARKER_ROOT,
            profile,
            session_id,
            ROBOT_MARKER_FILE,
        )
    if role == "mount":
        return relative_join(
            ROBOT_INPUT_ROOT,
            profile,
            ROBOT_MOUNT_FILE,
        )
    if role == "pair_original":
        return relative_join(
            ROBOT_PLACEMENT_ROOT,
            profile,
            "pairs",
            session_id,
            session_id,
            PAIR_ORIGINAL_FILE,
        )
    if role == "pair_adjusted":
        return relative_join(
            ROBOT_PLACEMENT_ROOT,
            profile,
            "pairs",
            session_id,
            session_id,
            PAIR_ADJUSTED_FILE,
        )
    if role == "robot_marker_adjustment":
        return relative_join(
            ROBOT_PLACEMENT_ROOT,
            profile,
            ROBOT_MARKER_ADJUSTMENT_ROOT,
            session_id,
            ROBOT_MARKER_ADJUSTMENT_FILE,
        )
    raise SyncError(f"unsupported restore role: {role}")


def restore_backup(adb, backup_dir, output_root, now=None):
    now = now or utc_now()
    backup_dir = Path(backup_dir).expanduser()
    manifest = validate_manifest(backup_dir)
    profiles = sorted(manifest["_validated_profiles"])

    adb.force_stop(PACKAGE_NAME)
    pre_restore = create_backup(
        adb,
        output_root,
        prefix="pre_restore",
        now=now,
    )
    session_id = choose_restore_session_id(adb, profiles, now)

    restored = []
    for entry in manifest["files"]:
        role = entry["role"]
        profile = entry.get("profile")
        destination = _restore_destination(
            role,
            profile,
            session_id,
        )
        payload = _resolved_child(
            backup_dir,
            entry["payload_relative_path"],
        )
        parent = str(PurePosixPath(destination).parent)
        adb.mkdir(parent)
        adb.push(payload, destination)
        remote_size = adb.stat(destination).size
        local_size = payload.stat().st_size
        if remote_size != local_size:
            raise SyncError(
                f"restored byte size mismatch: {destination}: "
                f"local={local_size}, remote={remote_size}"
            )
        restored.append((role, profile, destination))

    touch_priority = {
        "mount": 0,
        "pair_adjusted": 1,
        "robot_marker_adjustment": 1,
        "pair_original": 2,
        "umi_left": 3,
        "umi_right": 3,
        "robot_marker": 4,
        "table": 5,
    }
    for role, _, destination in sorted(
        restored,
        key=lambda value: touch_priority[value[0]],
    ):
        adb.touch(destination)

    directories = []
    for profile in profiles:
        directories.append(
            relative_join(
                ROBOT_PLACEMENT_ROOT,
                profile,
                "pairs",
                session_id,
                session_id,
            )
        )
        directories.append(
            relative_join(
                ROBOT_PLACEMENT_ROOT,
                profile,
                ROBOT_MARKER_ADJUSTMENT_ROOT,
                session_id,
            )
        )
    directories.append(relative_join(UMI_ROOT, session_id))
    for profile in profiles:
        directories.append(
            relative_join(ROBOT_MARKER_ROOT, profile, session_id)
        )
    directories.append(relative_join(TABLE_ROOT, session_id))
    for directory in directories:
        adb.touch(directory)

    return {
        "session_id": session_id,
        "source_backup": str(backup_dir),
        "pre_restore_backup": str(pre_restore),
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Back up or restore the latest runtime calibration artifacts "
            "for the Meta Quest passthrough sample app."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    backup_parser = subparsers.add_parser(
        "backup",
        help="Pull the latest runtime-ready artifact set.",
    )
    backup_parser.add_argument("--serial", help="ADB device serial")
    backup_parser.add_argument(
        "--output-root",
        default=str(DEFAULT_BACKUP_ROOT),
        help=f"Backup root. Default: {DEFAULT_BACKUP_ROOT}",
    )

    restore_parser = subparsers.add_parser(
        "restore",
        help="Restore a backup into new latest sessions.",
    )
    restore_parser.add_argument(
        "backup_directory",
        nargs="?",
        help=(
            "Backup directory. If omitted, use the newest valid backup_* "
            "under --output-root."
        ),
    )
    restore_parser.add_argument("--serial", help="ADB device serial")
    restore_parser.add_argument(
        "--output-root",
        default=str(DEFAULT_BACKUP_ROOT),
        help=f"Backup root and pre-restore destination. Default: {DEFAULT_BACKUP_ROOT}",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        serial = select_device(args.serial)
        adb = AdbClient(serial)
        output_root = Path(args.output_root).expanduser()
        if args.command == "backup":
            backup_dir = create_backup(adb, output_root)
            print(f"Backup complete: {backup_dir}")
            return 0

        backup_dir = (
            Path(args.backup_directory).expanduser()
            if args.backup_directory
            else select_latest_backup(output_root)
        )
        result = restore_backup(
            adb,
            backup_dir,
            output_root,
        )
        print(f"Restore complete: session={result['session_id']}")
        print(f"Source backup: {result['source_backup']}")
        print(f"Pre-restore backup: {result['pre_restore_backup']}")
        print("The app remains stopped. Launch it when ready.")
        return 0
    except SyncError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
