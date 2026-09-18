#!/usr/bin/env python3
"""Verify and extract a pinned manufacturer simulator archive into a cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.parse
import urllib.request


class ArtifactError(RuntimeError):
    """Raised when an artifact cannot be safely fetched or extracted."""


class DependencyError(ArtifactError):
    """Raised when tar/zstd extraction support is unavailable."""


_SAFE_CACHE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CACHE_MARKER = ".manufacturer-sim.sha256"


def _tar_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("TAR_OPTIONS", None)
    return environment


def _load_manifest(path: Path) -> dict:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ArtifactError("manifest cannot be read") from exc
    try:
        if path.suffix.lower() == ".json":
            manifest = json.loads(payload.decode("utf-8"))
        else:
            manifest = tomllib.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ArtifactError("manifest is not valid JSON/TOML") from exc
    if not isinstance(manifest, dict):
        raise ArtifactError("manifest root must be a table/object")
    return manifest


def _require_extract_dependencies() -> str:
    tar = shutil.which("tar")
    zstd = shutil.which("zstd")
    if tar is None or zstd is None:
        raise DependencyError(
            "manufacturer simulator extraction requires GNU tar with --zstd and the zstd executable"
        )
    try:
        result = subprocess.run(
            [tar, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=_tar_environment(),
        )
    except OSError as exc:
        raise DependencyError(
            "manufacturer simulator extraction requires GNU tar with --zstd and the zstd executable"
        ) from exc
    if result.returncode != 0 or "--zstd" not in result.stdout:
        raise DependencyError(
            "manufacturer simulator extraction requires GNU tar with --zstd and the zstd executable"
        )
    return tar


def _manifest_identity(manifest: dict) -> tuple[str, str, str, int]:
    artifact = manifest.get("artifact")
    version = manifest.get("version")
    digest = manifest.get("sha256")
    size = manifest.get("size_bytes")
    if not isinstance(artifact, str) or not _SAFE_CACHE_COMPONENT.fullmatch(artifact):
        raise ArtifactError("manifest artifact is missing or unsafe")
    if not isinstance(version, str) or not _SAFE_CACHE_COMPONENT.fullmatch(version):
        raise ArtifactError("manifest version is missing or unsafe")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest.lower()):
        raise ArtifactError("manifest sha256 must be a 64-character hexadecimal digest")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ArtifactError("manifest size_bytes must be a non-negative integer")
    return artifact, version, digest.lower(), size


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ArtifactError("archive cannot be read") from exc
    return digest.hexdigest()


def _verified_download_url(manifest: dict) -> str | None:
    publish = manifest.get("publish")
    containers = [manifest]
    if isinstance(publish, dict):
        containers.append(publish)
    for container in containers:
        url = container.get("download_url") or container.get("drive_url")
        verified = container.get("download_url_verified") or container.get("url_verified")
        if url is None:
            continue
        if verified is not True or not isinstance(url, str):
            raise ArtifactError("manifest URL exists but is not marked verified")
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ArtifactError("verified artifact URL must be credential-free HTTPS")
        return url
    return None


def _download(manifest: dict, destination: Path) -> Path:
    url = _verified_download_url(manifest)
    if url is None:
        raise ArtifactError("a manually supplied --archive is required; no verified URL is available")
    try:
        with urllib.request.urlopen(url, timeout=30) as response, destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise ArtifactError("verified artifact download failed") from exc
    return destination


def _verify_archive(archive: Path, expected_digest: str, expected_size: int) -> None:
    try:
        actual_size = archive.stat().st_size
    except OSError as exc:
        raise ArtifactError("archive cannot be read") from exc
    if actual_size != expected_size:
        raise ArtifactError("archive size does not match manifest")
    if _sha256(archive) != expected_digest:
        raise ArtifactError("archive SHA256 does not match manifest")


def _validate_member_names(tar: str, archive: Path) -> None:
    result = subprocess.run(
        [tar, "--list", "--zstd", "--file", str(archive)],
        check=False,
        capture_output=True,
        text=True,
        env=_tar_environment(),
    )
    if result.returncode != 0:
        raise ArtifactError("archive member validation failed")
    names = result.stdout.splitlines()
    if not names:
        raise ArtifactError("archive contains no members")
    for name in names:
        member = PurePosixPath(name)
        if member.is_absolute() or ".." in member.parts or not name or "\x00" in name:
            raise ArtifactError("archive contains an unsafe member path")
    verbose = subprocess.run(
        [tar, "--list", "--verbose", "--zstd", "--file", str(archive)],
        check=False,
        capture_output=True,
        text=True,
        env=_tar_environment(),
    )
    if verbose.returncode != 0:
        raise ArtifactError("archive member type validation failed")
    for line in verbose.stdout.splitlines():
        if line and line[0] not in {"-", "d"}:
            raise ArtifactError("archive may contain only regular files and directories")


def _cache_matches(cache: Path, expected_digest: str) -> bool:
    if not cache.exists():
        return False
    if not cache.is_dir() or cache.is_symlink():
        raise ArtifactError("versioned cache path exists but is not a directory")
    marker = cache / _CACHE_MARKER
    try:
        cached_digest = marker.read_text(encoding="ascii").strip().lower()
    except OSError as exc:
        raise ArtifactError("existing cache has no verifiable artifact hash") from exc
    if cached_digest != expected_digest:
        raise ArtifactError("existing cache artifact hash differs from manifest")
    return True


def fetch(
    manifest_path: Path,
    output_dir: Path,
    archive_path: Path | None = None,
) -> Path:
    """Verify the pinned archive and extract it into an artifact-version cache."""

    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    manifest = _load_manifest(manifest_path)
    artifact, version, expected_digest, expected_size = _manifest_identity(manifest)
    tar = _require_extract_dependencies()

    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise ArtifactError("output directory must be a real directory")

    downloaded: Path | None = None
    if archive_path is None:
        file_handle, download_name = tempfile.mkstemp(
            prefix=f".{artifact}-{version}.", suffix=".tar.zst", dir=output_dir
        )
        os.close(file_handle)
        downloaded = Path(download_name)
        archive = _download(manifest, downloaded)
    else:
        archive = Path(archive_path)

    try:
        _verify_archive(archive, expected_digest, expected_size)
        cache = output_dir / f"{artifact}-{version}"
        if _cache_matches(cache, expected_digest):
            return cache
        _validate_member_names(tar, archive)

        temporary_cache = Path(tempfile.mkdtemp(prefix=f".{cache.name}.", dir=output_dir))
        try:
            result = subprocess.run(
                [
                    tar,
                    "--extract",
                    "--zstd",
                    "--file",
                    str(archive),
                    "--directory",
                    str(temporary_cache),
                    "--no-same-owner",
                    "--no-same-permissions",
                    "--delay-directory-restore",
                ],
                check=False,
                capture_output=True,
                env=_tar_environment(),
            )
            if result.returncode != 0:
                raise ArtifactError("tar --zstd failed while extracting the simulator archive")
            (temporary_cache / _CACHE_MARKER).write_text(
                f"{expected_digest}\n", encoding="ascii", newline="\n"
            )
            try:
                temporary_cache.rename(cache)
            except FileExistsError as exc:
                raise ArtifactError("versioned cache appeared during extraction") from exc
        except Exception:
            shutil.rmtree(temporary_cache, ignore_errors=True)
            raise
        return cache
    finally:
        if downloaded is not None:
            downloaded.unlink(missing_ok=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cache = fetch(args.manifest, args.output_dir, args.archive)
    except ArtifactError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
