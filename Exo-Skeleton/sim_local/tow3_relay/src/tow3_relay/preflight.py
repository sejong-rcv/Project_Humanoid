from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess
from urllib.request import Request, urlopen

from .config import Tow3Config


class PreflightError(RuntimeError):
    pass


@dataclass(frozen=True)
class Tow3DetectedConfig:
    domain_id: int
    namespace: str


def validate_detected(expected: Tow3Config, detected: Tow3DetectedConfig) -> None:
    if expected.domain_id != detected.domain_id or expected.namespace != detected.namespace:
        raise PreflightError(
            "Configured TOW3 endpoint "
            f"({expected.domain_id}, {expected.namespace}) does not match "
            f"Detected endpoint ({detected.domain_id}, {detected.namespace})"
        )


def parse_route_interface(output: str) -> str:
    tokens = output.split()
    try:
        device = tokens[tokens.index("dev") + 1]
    except (ValueError, IndexError) as exc:
        raise PreflightError("could not resolve route interface") from exc
    if not device:
        raise PreflightError("empty route interface")
    return device


def resolve_route_interface(ip: str) -> str:
    try:
        result = subprocess.run(["ip", "route", "get", ip], check=True,
                                capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PreflightError(f"route lookup failed for {ip}: {exc}") from exc
    return parse_route_interface(result.stdout)


def _find_config(payload: object) -> Tow3DetectedConfig:
    if isinstance(payload, dict):
        network = payload.get("network")
        general = payload.get("general")
        if isinstance(network, dict) and isinstance(general, dict):
            if "domainId" in network and "namespace" in general:
                return Tow3DetectedConfig(int(network["domainId"]), str(general["namespace"]))
        for key in ("data", "message", "config", "result"):
            if key in payload:
                try:
                    return _find_config(payload[key])
                except PreflightError:
                    pass
    raise PreflightError("get_config response lacked network.domainId/general.namespace")


def probe_tow3(ip: str, config: Tow3Config) -> Tow3DetectedConfig:
    request = Request(f"http://{ip}:{config.http_port}/", method="GET")
    try:
        with urlopen(request, timeout=2.0) as response:
            if response.status != 200:
                raise PreflightError(f"TOW3 HTTP returned {response.status}")
    except PreflightError:
        raise
    except OSError as exc:
        raise PreflightError(f"TOW3 HTTP unreachable at {ip}: {exc}") from exc

    try:
        from websockets.sync.client import connect

        with connect(f"ws://{ip}:{config.websocket_port}", open_timeout=2.0,
                     close_timeout=1.0) as ws:
            ws.send(json.dumps({"cmd": "get_config"}))
            payload = None
            for _ in range(50):
                candidate = json.loads(ws.recv(timeout=2.0))
                if isinstance(candidate, dict) and candidate.get("type") == "config":
                    payload = candidate
                    break
            if payload is None:
                raise PreflightError("get_config response not received")
    except Exception as exc:
        raise PreflightError(f"TOW3 WebSocket get_config failed: {exc}") from exc
    return _find_config(payload)
