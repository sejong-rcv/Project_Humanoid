"""Loopback-only read API for trace replay and monitor snapshots."""

from __future__ import annotations

import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Mapping
from urllib.parse import unquote, urlsplit

from .approach_config import APPROACH_DEMO_CONFIG, ApproachConfig
from .approach_scenarios import (
    APPROACH_SCENARIO_NAMES,
    evaluate_approach_run,
    get_approach_scenario_definition,
    make_approach_scenario_source,
)
from .approach_sources import (
    ApproachJsonlTraceSource,
    ApproachTraceSource,
    materialize_approach_trace,
)
from .config import DEMO_CONFIG, MonitorConfig
from .monitor import evaluate_run
from .scenarios import (
    SCENARIO_NAMES,
    get_scenario_definition,
    make_scenario_source,
)
from .sources import JsonlTraceSource, TraceSource, materialize_trace
from .stage_a_scenarios import (
    STAGE_A_SCENARIO_DESCRIPTIONS,
    STAGE_A_SCENARIO_NAMES,
    evaluate_stage_a_scenario,
)

_STATIC_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    id: str
    description: str
    source: TraceSource


@dataclass(frozen=True, slots=True)
class ApproachCatalogEntry:
    id: str
    description: str
    source: ApproachTraceSource


@dataclass(frozen=True, slots=True)
class StageACatalogEntry:
    id: str
    description: str


def build_catalog(jsonl_path: Path | None = None) -> dict[str, CatalogEntry]:
    catalog = {
        name: CatalogEntry(
            id=name,
            description=get_scenario_definition(name).description,
            source=make_scenario_source(name),
        )
        for name in SCENARIO_NAMES
    }
    if jsonl_path is not None:
        source = JsonlTraceSource(jsonl_path)
        materialize_trace(source)
        catalog["jsonl-replay"] = CatalogEntry(
            id="jsonl-replay",
            description=f"JSONL replay: {jsonl_path.name}",
            source=source,
        )
    return catalog


def build_approach_catalog(
    jsonl_path: Path | None = None,
) -> dict[str, ApproachCatalogEntry]:
    catalog = {
        name: ApproachCatalogEntry(
            id=name,
            description=get_approach_scenario_definition(name).description,
            source=make_approach_scenario_source(name),
        )
        for name in APPROACH_SCENARIO_NAMES
    }
    if jsonl_path is not None:
        source = ApproachJsonlTraceSource(jsonl_path)
        materialize_approach_trace(source)
        catalog["approach-jsonl-replay"] = ApproachCatalogEntry(
            id="approach-jsonl-replay",
            description=f"Approach JSONL replay: {jsonl_path.name}",
            source=source,
        )
    return catalog


def build_stage_a_catalog() -> dict[str, StageACatalogEntry]:
    return {
        name: StageACatalogEntry(
            id=name,
            description=STAGE_A_SCENARIO_DESCRIPTIONS[name],
        )
        for name in STAGE_A_SCENARIO_NAMES
    }


def serialize_source(
    source: TraceSource, config: MonitorConfig = DEMO_CONFIG
) -> dict[str, object]:
    run = materialize_trace(source)
    snapshots = evaluate_run(run, config)
    return {
        "metadata": run.metadata.to_dict(),
        "config": config.to_dict(),
        "samples": [sample.to_dict() for sample in run.samples],
        "snapshots": [snapshot.to_dict() for snapshot in snapshots],
    }


def serialize_approach_source(
    source: ApproachTraceSource,
    config: ApproachConfig = APPROACH_DEMO_CONFIG,
) -> dict[str, object]:
    run = materialize_approach_trace(source)
    evaluation = evaluate_approach_run(run, config)
    return {
        "metadata": run.metadata.to_dict(),
        "config": config.to_dict(),
        "validity_boundary": "VISUAL_PREGRASP_ONLY",
        "samples": [sample.to_dict() for sample in run.samples],
        "snapshots": [snapshot.to_dict() for snapshot in evaluation.snapshots],
        "adapter": {
            "kind": "SIMULATED",
            "request_count": evaluation.adapter_request_count,
        },
    }


def serialize_stage_a_scenario(name: str) -> dict[str, object]:
    evaluation = evaluate_stage_a_scenario(name)
    return {
        "metadata": evaluation.metadata.to_dict(),
        "config": {"version": "stage-a-demo-v0", "demo_only": True},
        "validity_boundary": "SYNTHETIC_ORCHESTRATION_ONLY",
        "samples": [action.to_dict() for action in evaluation.actions],
        "snapshots": [snapshot.to_dict() for snapshot in evaluation.snapshots],
        "adapter": evaluation.adapter_summary,
    }


def create_server(
    port: int,
    catalog: Mapping[str, CatalogEntry],
    initial_scenario: str,
    config: MonitorConfig = DEMO_CONFIG,
    *,
    approach_catalog: Mapping[str, ApproachCatalogEntry] | None = None,
    initial_approach_scenario: str = "approach_success",
    approach_config: ApproachConfig = APPROACH_DEMO_CONFIG,
    stage_a_catalog: Mapping[str, StageACatalogEntry] | None = None,
    initial_stage_a_scenario: str = "stage_a_success",
) -> ThreadingHTTPServer:
    if initial_scenario not in catalog:
        raise ValueError(f"unknown initial scenario: {initial_scenario}")

    immutable_catalog = dict(catalog)
    immutable_approach_catalog = dict(
        build_approach_catalog() if approach_catalog is None else approach_catalog
    )
    if initial_approach_scenario not in immutable_approach_catalog:
        raise ValueError(
            f"unknown initial approach scenario: {initial_approach_scenario}"
        )
    immutable_stage_a_catalog = dict(
        build_stage_a_catalog() if stage_a_catalog is None else stage_a_catalog
    )
    if initial_stage_a_scenario not in immutable_stage_a_catalog:
        raise ValueError(
            f"unknown initial Stage-A scenario: {initial_stage_a_scenario}"
        )

    class MonitorRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
            path = unquote(urlsplit(self.path).path)
            if path.startswith("/api/"):
                try:
                    self._serve_api(path)
                except Exception as error:  # pragma: no cover - defensive boundary
                    self.log_error("API request failed: %s", error)
                    self._send_json(500, {"error": "internal_server_error"})
                return
            asset = _STATIC_ASSETS.get(path)
            if asset is None:
                self._send_json(404, {"error": "not_found"})
                return
            filename, content_type = asset
            body = (
                files("robot_agent_monitor")
                .joinpath("web")
                .joinpath(filename)
                .read_bytes()
            )
            self._send_bytes(200, body, content_type)

        def _serve_api(self, path: str) -> None:
            if path == "/api/stage-a/config":
                self._send_json(
                    200,
                    {
                        "initial_scenario": initial_stage_a_scenario,
                        "executive": {
                            "version": "stage-a-demo-v0",
                            "demo_only": True,
                        },
                        "validity_boundary": "SYNTHETIC_ORCHESTRATION_ONLY",
                    },
                )
                return

            if path == "/api/stage-a/scenarios":
                self._send_json(
                    200,
                    {
                        "scenarios": [
                            {
                                "id": entry.id,
                                "description": entry.description,
                                "data_origin": "SYNTHETIC",
                                "transport_kind": "BUILTIN_SCENARIO",
                            }
                            for entry in immutable_stage_a_catalog.values()
                        ]
                    },
                )
                return

            stage_a_prefix = "/api/stage-a/scenarios/"
            if path.startswith(stage_a_prefix):
                scenario_id = path.removeprefix(stage_a_prefix)
                if (
                    scenario_id not in immutable_stage_a_catalog
                    or "/" in scenario_id
                ):
                    self._send_json(
                        404,
                        {"error": "stage_a_scenario_not_found"},
                    )
                    return
                self._send_json(200, serialize_stage_a_scenario(scenario_id))
                return

            if path == "/api/approach/config":
                self._send_json(
                    200,
                    {
                        "initial_scenario": initial_approach_scenario,
                        "monitor": approach_config.to_dict(),
                        "validity_boundary": "VISUAL_PREGRASP_ONLY",
                    },
                )
                return

            if path == "/api/approach/scenarios":
                scenarios = [
                    {
                        "id": entry.id,
                        "description": entry.description,
                        "data_origin": entry.source.metadata.data_origin,
                        "transport_kind": entry.source.metadata.transport_kind.value,
                    }
                    for entry in immutable_approach_catalog.values()
                ]
                self._send_json(200, {"scenarios": scenarios})
                return

            approach_prefix = "/api/approach/scenarios/"
            if path.startswith(approach_prefix):
                scenario_id = path.removeprefix(approach_prefix)
                entry = immutable_approach_catalog.get(scenario_id)
                if entry is None or "/" in scenario_id:
                    self._send_json(
                        404, {"error": "approach_scenario_not_found"}
                    )
                    return
                self._send_json(
                    200, serialize_approach_source(entry.source, approach_config)
                )
                return

            if path == "/api/config":
                self._send_json(
                    200,
                    {
                        "initial_scenario": initial_scenario,
                        "monitor": config.to_dict(),
                    },
                )
                return

            if path == "/api/scenarios":
                scenarios = [
                    {
                        "id": entry.id,
                        "description": entry.description,
                        "data_origin": entry.source.metadata.data_origin,
                        "transport_kind": entry.source.metadata.transport_kind.value,
                    }
                    for entry in immutable_catalog.values()
                ]
                self._send_json(200, {"scenarios": scenarios})
                return

            prefix = "/api/scenarios/"
            if path.startswith(prefix):
                scenario_id = path.removeprefix(prefix)
                entry = immutable_catalog.get(scenario_id)
                if entry is None or "/" in scenario_id:
                    self._send_json(404, {"error": "scenario_not_found"})
                    return
                self._send_json(200, serialize_source(entry.source, config))
                return

            self._send_json(404, {"error": "not_found"})

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", port), MonitorRequestHandler)
