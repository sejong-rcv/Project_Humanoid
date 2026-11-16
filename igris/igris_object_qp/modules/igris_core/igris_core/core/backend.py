"""SDK-neutral backend contract shared by real and simulated execution."""

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Protocol, Sequence


class ExecutionProfile(str, Enum):
    REAL = "real"
    SIM = "sim"


@dataclass(frozen=True)
class BackendCapabilities:
    profile: ExecutionProfile
    services_emulated: bool = False
    supports_lowcmd: bool = True


class Backend(Protocol):
    capabilities: BackendCapabilities

    def connect(self) -> None: pass
    def close(self) -> None: pass
    def clock(self) -> float: pass
    def sleep_until(self, deadline: float) -> None: pass
    def snapshot(self) -> dict: pass
    def require_quiet(self, seconds: float | None = None) -> None: pass
    def command(self, name: str) -> float: pass
    def wait_home(self, *, after: float, timeout: float = 20.0) -> None: pass
    def wait_low(self, settle_s: float = 2.0, timeout: float = 10.0) -> None: pass
    def wait_walk_standby(self, *, after: float, timeout: float = 10.0) -> None: pass
    def wait_walk_low(self, settle_s: float = 2.0, timeout: float = 10.0) -> None: pass
    def acquire(self, *, allow_other_writer: bool = False) -> None: pass
    def publish(self, command: Mapping[str, Sequence[float]]) -> None: pass
    def hold(self) -> None: pass
    def release_overlay(self) -> None: pass
