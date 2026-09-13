#!/usr/bin/env python3
"""Build a deterministic, redistribution-gated manufacturer simulator archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Iterable


ARTIFACT_NAME = "igris-manufacturer-sim"
SCHEMA_VERSION = 1


class ArtifactError(RuntimeError):
    """Raised when an artifact cannot be safely packaged."""


class DependencyError(ArtifactError):
    """Raised when deterministic archive dependencies are unavailable."""


_EXCLUDED_DIRECTORY_NAMES = {
    ".cache",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "builds",
    "cache",
    "cmake-build-debug",
    "cmake-build-release",
    "dist",
    "logs",
    "raw-trace",
    "raw-traces",
    "raw_trace",
    "raw_traces",
    "trace",
    "traces",
}
_EXCLUDED_FILE_PATTERNS = (
    re.compile(r".*\.py[co]$", re.IGNORECASE),
    re.compile(r".*\.(?:bag|db3|mcap|pcap|pcapng|raw|trace)$", re.IGNORECASE),
    re.compile(r".*\.trace\..*$", re.IGNORECASE),
    re.compile(r".*(?:^|/)(?:raw[-_]?trace|trace[-_]?raw)(?:[._-].*)?$", re.IGNORECASE),
    re.compile(r".*~$"),
)
_README_NAMES = ("README.md", "README", "README.txt")
_SAFE_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*\Z")
_MODEL_SUFFIXES = {
    ".dae",
    ".mjcf",
    ".obj",
    ".sdf",
    ".stl",
    ".urdf",
    ".usd",
    ".usda",
    ".usdc",
}
_AUTHORIZATION_PATTERNS = (
    re.compile(r"\b(?:redistribution|redistribute)\s*(?::|=|is)?\s*(?:explicitly\s+)?(?:allowed|approved|authorized|permitted)\b", re.IGNORECASE),
    re.compile(r"\b(?:allowed|approved|authorized|permitted)\s+(?:for|to)\s+(?:redistribution|redistribute)\b", re.IGNORECASE),
    re.compile(r"\bpermission\s+(?:is\s+)?granted\s+(?:for|to)\s+(?:redistribution|redistribute)\b", re.IGNORECASE),
    re.compile(r"\bredistribution\s+(?:permission|authorization)\s*(?::|=|is|has\s+been)?\s*(?:explicitly\s+)?(?:granted|approved|authorized)\b", re.IGNORECASE),
    re.compile(r"\b(?:explicitly\s+)?authorized\s+(?:for|to)\s+redistribut(?:ion|e)\b", re.IGNORECASE),
    re.compile(r"\bmay\s+be\s+redistributed\b", re.IGNORECASE),
    re.compile(r"\bredistribution\s*(?::|=|is)?\s*yes\b", re.IGNORECASE),
    re.compile(r"\bredistributable\b", re.IGNORECASE),
)
_DENIAL_PATTERNS = (
    re.compile(r"\b(?:redistribution|redistribute)\s*(?::|=|is)?\s*(?:not|never)\s+(?:allowed|approved|authorized|permitted)\b", re.IGNORECASE),
    re.compile(r"\b(?:no|without)\s+(?:redistribution\s+)?(?:authorization|permission)\b", re.IGNORECASE),
    re.compile(r"\b(?:redistribution|redistribute)\s*(?::|=|is)?\s*(?:forbidden|prohibited|blocked)\b", re.IGNORECASE),
)
_OPEN_LICENSE_PATTERN = re.compile(
    r"\b(?:MIT|Apache(?:\s+License)?(?:\s+2(?:\.0)?)?|BSD(?:[- ](?:2|3)[- ]Clause)?|ISC|MPL[- ]?2(?:\.0)?|GPL(?:v?[23])?|LGPL(?:v?[23])?|public\s+domain)\b",
    re.IGNORECASE,
)


def _require_archive_dependencies() -> None:
    tar = shutil.which("tar")
    zstd = shutil.which("zstd")
    if tar is None or zstd is None:
        raise DependencyError(
            "deterministic .tar.zst support requires GNU tar with --zstd and the zstd executable"
        )
    try:
        environment = os.environ.copy()
        environment.pop("TAR_OPTIONS", None)
        result = subprocess.run(
            [tar, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
    except OSError as exc:
        raise DependencyError(
            "deterministic .tar.zst support requires GNU tar with --zstd and the zstd executable"
        ) from exc
    if result.returncode != 0 or "--zstd" not in result.stdout:
        raise DependencyError(
            "deterministic .tar.zst support requires GNU tar with --zstd and the zstd executable"
        )


def _is_excluded(relative_path: Path, *, is_dir: bool) -> bool:
    lowered_parts = tuple(part.lower() for part in relative_path.parts)
    if any(part in _EXCLUDED_DIRECTORY_NAMES for part in lowered_parts):
        return True
    if any(
        part.endswith(".egg-info")
        or part == "cmakefiles"
        or part.startswith("build-")
        for part in lowered_parts
    ):
        return True
    if is_dir:
        return False
    return any(pattern.fullmatch(relative_path.as_posix()) for pattern in _EXCLUDED_FILE_PATTERNS)


def _source_members(source_dir: Path) -> list[Path]:
    members: list[Path] = []
    for root, directory_names, file_names in os.walk(source_dir, topdown=True, followlinks=False):
        root_path = Path(root)
        directory_names[:] = sorted(
            name
            for name in directory_names
            if not _is_excluded((root_path / name).relative_to(source_dir), is_dir=True)
        )
        for directory_name in directory_names:
            relative = (root_path / directory_name).relative_to(source_dir)
            if (source_dir / relative).is_symlink():
                raise ArtifactError(f"symbolic links are not permitted in the source tree: {relative}")
            members.append(relative)
        for file_name in sorted(file_names):
            relative = (root_path / file_name).relative_to(source_dir)
            if _is_excluded(relative, is_dir=False):
                continue
            path = source_dir / relative
            if path.is_symlink():
                raise ArtifactError(f"symbolic links are not permitted in the source tree: {relative}")
            if not path.is_file():
                raise ArtifactError(f"unsupported source member: {relative}")
            if "\n" in relative.as_posix() or "\r" in relative.as_posix():
                raise ArtifactError("source member names must not contain newlines")
            members.append(relative)
    return sorted(members, key=lambda item: item.as_posix().encode("utf-8"))


def _find_readme(source_dir: Path) -> Path:
    for name in _README_NAMES:
        candidate = source_dir / name
        if candidate.is_file() and not candidate.is_symlink():
            return candidate
    raise ArtifactError("source README with a license/redistribution note is required")


def _redistribution_note(readme: Path) -> str:
    try:
        text = readme.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ArtifactError("source README must be readable UTF-8 text") from exc

    evidence_lines = [
        line.strip()
        for line in text.splitlines()
        if re.search(r"\b(?:licen[cs]e|redistribut(?:ion|e|able))\b", line, re.IGNORECASE)
    ]
    if not evidence_lines:
        raise ArtifactError("source README must contain an explicit license/redistribution note")

    note = " ".join(evidence_lines)
    if any(pattern.search(note) for pattern in _DENIAL_PATTERNS):
        raise ArtifactError("source README does not authorize redistribution")

    explicitly_authorized = any(pattern.search(note) for pattern in _AUTHORIZATION_PATTERNS)
    restricted_or_unknown = bool(re.search(r"\b(?:proprietary|unknown|unverified|undetermined)\b", note, re.IGNORECASE))
    open_license = bool(_OPEN_LICENSE_PATTERN.search(note))
    if restricted_or_unknown and not explicitly_authorized:
        raise ArtifactError(
            "source README reports proprietary/unknown redistribution without explicit authorization"
        )
    if not explicitly_authorized and not open_license:
        raise ArtifactError("source README does not provide affirmative redistribution authority")
    return note


def _require_executable_and_model(source_dir: Path, members: Iterable[Path]) -> None:
    executable_found = False
    model_found = False
    for relative in members:
        path = source_dir / relative
        if not path.is_file():
            continue
        lowered = relative.as_posix().lower()
        mode = path.stat().st_mode
        if mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH) and re.search(
            r"(?:^|[/_.-])(?:sim|simulator|launch|start)(?:$|[/_.-])", lowered
        ):
            executable_found = True
        suffix = path.suffix.lower()
        model_named = any(
            marker in {part.lower() for part in relative.parts}
            for marker in ("model", "models", "asset", "assets")
        ) or bool(re.search(r"(?:^|[/_.-])(?:robot|model)(?:$|[/_.-])", lowered))
        if suffix in _MODEL_SUFFIXES or (suffix == ".xml" and model_named) or model_named:
            model_found = True
    if not executable_found:
        raise ArtifactError("source tree must contain an executable simulator entrypoint")
    if not model_found:
        raise ArtifactError("source tree must contain an explicit simulator model/asset")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar_path(archive: Path) -> Path:
    return archive.with_name(f"{archive.name.removesuffix('.tar.zst')}.sha256")


def package(
    source_dir: Path,
    archive: Path,
    *,
    version,
    sdk_version,
    simulator_version,
    ubuntu,
    python,
    domain,
    namespace,
    timestep,
    seed,
) -> dict:
    """Package an explicitly supplied and redistribution-authorized source tree."""

    source_dir = Path(source_dir).resolve()
    archive = Path(archive).resolve()
    if not source_dir.is_dir():
        raise ArtifactError("source directory does not exist or is not a directory")
    if archive.name.endswith(".tar.zst") is False:
        raise ArtifactError("archive path must end with .tar.zst")
    if archive == source_dir or source_dir in archive.parents:
        raise ArtifactError("archive output must be outside the source directory")
    if archive.exists():
        raise ArtifactError("refusing to overwrite an existing archive")
    if _sidecar_path(archive).exists():
        raise ArtifactError("refusing to overwrite an existing SHA256 sidecar")
    version_value = str(version)
    if not _SAFE_VERSION.fullmatch(version_value):
        raise ArtifactError("version must be a safe non-empty filename component")
    text_fields = {
        "sdk_version": sdk_version,
        "simulator_version": simulator_version,
        "ubuntu": ubuntu,
        "python": python,
        "namespace": namespace,
    }
    if any(not str(value).strip() for value in text_fields.values()):
        raise ArtifactError("version, platform, endpoint, and simulator fields must be non-empty")
    try:
        domain_value = int(domain)
        timestep_value = float(timestep)
        seed_value = int(seed)
    except (TypeError, ValueError) as exc:
        raise ArtifactError("domain, timestep, and seed must be numeric") from exc
    if domain_value < 0 or timestep_value <= 0 or not math.isfinite(timestep_value):
        raise ArtifactError("domain must be non-negative and timestep must be positive and finite")

    _require_archive_dependencies()
    members = _source_members(source_dir)
    readme = _find_readme(source_dir)
    redistribution = _redistribution_note(readme)
    _require_executable_and_model(source_dir, members)

    archive.parent.mkdir(parents=True, exist_ok=True)
    tar = shutil.which("tar")
    assert tar is not None
    environment = os.environ.copy()
    environment.pop("TAR_OPTIONS", None)
    environment["ZSTD_CLEVEL"] = "19"
    environment["ZSTD_NBTHREADS"] = "1"
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as member_file:
            member_list_path = Path(member_file.name)
            for relative in members:
                member_file.write(os.fsencode(relative.as_posix()) + b"\0")
        result = subprocess.run(
            [
                tar,
                "--create",
                "--zstd",
                "--file",
                str(archive),
                "--directory",
                str(source_dir),
                "--sort=name",
                "--mtime=@0",
                "--owner=0",
                "--group=0",
                "--numeric-owner",
                "--mode=u=rwX,go=rX",
                "--format=posix",
                "--pax-option=delete=atime,delete=ctime",
                "--no-recursion",
                "--null",
                "--files-from",
                str(member_list_path),
            ],
            check=False,
            capture_output=True,
            env=environment,
        )
    except OSError as exc:
        archive.unlink(missing_ok=True)
        raise DependencyError("failed to run deterministic tar --zstd packaging") from exc
    finally:
        if "member_list_path" in locals():
            member_list_path.unlink(missing_ok=True)
    if result.returncode != 0:
        archive.unlink(missing_ok=True)
        raise ArtifactError("tar --zstd failed while creating the simulator archive")

    digest = _sha256(archive)
    size = archive.stat().st_size
    sidecar = _sidecar_path(archive)
    sidecar.write_text(f"{digest}  {archive.name}\n", encoding="ascii", newline="\n")
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact": ARTIFACT_NAME,
        "version": version_value,
        "archive": archive.name,
        "sha256": digest,
        "size_bytes": size,
        "sdk_version": str(sdk_version),
        "simulator_version": str(simulator_version),
        "platform": {"ubuntu": str(ubuntu), "python": str(python)},
        "endpoint": {"domain": domain_value, "namespace": str(namespace)},
        "fixed_timestep_s": timestep_value,
        "seed": seed_value,
        "redistribution": redistribution,
    }


def _toml_string(value: object) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def write_manifest(manifest: dict, path: Path) -> None:
    """Write the package result as a small deterministic TOML lock manifest."""

    lines = [
        f"schema_version = {int(manifest['schema_version'])}",
        f"artifact = {_toml_string(manifest['artifact'])}",
        f"version = {_toml_string(manifest['version'])}",
        f"archive = {_toml_string(manifest['archive'])}",
        f"sha256 = {_toml_string(manifest['sha256'])}",
        f"size_bytes = {int(manifest['size_bytes'])}",
        f"sdk_version = {_toml_string(manifest['sdk_version'])}",
        f"simulator_version = {_toml_string(manifest['simulator_version'])}",
        f"fixed_timestep_s = {float(manifest['fixed_timestep_s']):.17g}",
        f"seed = {int(manifest['seed'])}",
        f"redistribution = {_toml_string(manifest['redistribution'])}",
        "",
        "[platform]",
        f"ubuntu = {_toml_string(manifest['platform']['ubuntu'])}",
        f"python = {_toml_string(manifest['platform']['python'])}",
        "",
        "[endpoint]",
        f"domain = {int(manifest['endpoint']['domain'])}",
        f"namespace = {_toml_string(manifest['endpoint']['namespace'])}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--sdk-version", required=True)
    parser.add_argument("--simulator-version", required=True)
    parser.add_argument("--ubuntu", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--domain", type=int, required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--timestep", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    archive = args.output_dir / f"{ARTIFACT_NAME}-{args.version}.tar.zst"
    manifest_path = args.output_dir / "manufacturer_sim.lock.toml"
    try:
        if manifest_path.exists():
            raise ArtifactError("refusing to overwrite an existing local manifest")
        manifest = package(
            args.source_dir,
            archive,
            version=args.version,
            sdk_version=args.sdk_version,
            simulator_version=args.simulator_version,
            ubuntu=args.ubuntu,
            python=args.python,
            domain=args.domain,
            namespace=args.namespace,
            timestep=args.timestep,
            seed=args.seed,
        )
        write_manifest(manifest, manifest_path)
    except ArtifactError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
