import copy
import json
from pathlib import Path
import tomllib
import unittest


TEST_ROOT = Path(__file__).resolve().parent
FIXTURE_PATH = TEST_ROOT / "fixtures" / "manufacturer_simulator_interface.json"
CONFIG_PATH = TEST_ROOT.parent / "profiles" / "manufacturer_simulator_interface.toml"
REQUIRED_ENDPOINTS = ("lowcmd", "lowstate", "robotstate")
REQUIRED_SERVICE_ENDPOINTS = (
    "control_mode_request",
    "simulator_request",
    "torque_request",
)
SUPPORTED_TRANSPORTS = ("dds", "native_api")
ENDPOINT_STATUSES = ("source_declared", "runtime_verified", "unknown")
PLACEHOLDERS = {"", "unknown", "unset", "n/a", "none", "null"}


def _is_placeholder(value):
    return not isinstance(value, str) or value.strip().lower() in PLACEHOLDERS


def _validate_endpoint(name, endpoint, transport, adapter_ready):
    if not isinstance(endpoint, dict):
        raise ValueError(f"missing endpoint: {name}")
    status = endpoint.get("status")
    if status not in ENDPOINT_STATUSES:
        raise ValueError(f"invalid endpoint status: {name}")

    fields = ("topic", "message_type")
    if transport == "dds":
        fields += ("qos_preset",)
    if status == "unknown":
        for field in fields:
            if field not in endpoint:
                raise ValueError(f"missing endpoint {field}: {name}")
            if endpoint[field] is not None:
                raise ValueError(f"unknown endpoint {field} must be null: {name}")
    else:
        for field in fields:
            if _is_placeholder(endpoint.get(field)):
                raise ValueError(f"placeholder endpoint {field}: {name}")

    if adapter_ready and status != "runtime_verified":
        raise ValueError(f"adapter-ready endpoint is not runtime verified: {name}")
    if status == "runtime_verified" and endpoint.get("runtime_verified") is not True:
        raise ValueError(f"runtime endpoint flag is false: {name}")


def validate_interface(interface):
    adapter_ready = interface.get("adapter_ready")
    runtime_verified = interface.get("runtime_verified")
    if not isinstance(adapter_ready, bool):
        raise ValueError("adapter_ready must be boolean")
    if not isinstance(runtime_verified, bool):
        raise ValueError("runtime_verified must be boolean")

    transport = interface.get("transport")
    if transport not in SUPPORTED_TRANSPORTS:
        raise ValueError(f"unsupported transport: {transport!r}")
    if interface.get("transport_status") not in ENDPOINT_STATUSES:
        raise ValueError("invalid transport status")

    endpoints = interface.get("endpoints")
    if not isinstance(endpoints, dict):
        raise ValueError("missing endpoints mapping")
    for name in REQUIRED_ENDPOINTS:
        _validate_endpoint(name, endpoints.get(name), transport, adapter_ready)

    service_endpoints = interface.get("service_endpoints")
    if not isinstance(service_endpoints, dict):
        raise ValueError("missing service endpoints mapping")
    for name in REQUIRED_SERVICE_ENDPOINTS:
        _validate_endpoint(
            name,
            service_endpoints.get(name),
            transport,
            adapter_ready,
        )

    if interface.get("axis_count") != 31:
        raise ValueError("axis_count must be 31")
    if interface.get("kinematic_mode_count") != 5:
        raise ValueError("kinematic_mode_count must be 5")

    if adapter_ready:
        if not runtime_verified:
            raise ValueError("adapter-ready interface is not runtime verified")
        if interface.get("transport_status") != "runtime_verified":
            raise ValueError("adapter-ready transport is not runtime verified")
        if interface.get("source", {}).get("configuration_conflict"):
            raise ValueError("adapter-ready interface has a configuration conflict")


class SimulatorInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.interface = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        cls.config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def test_frozen_interface_is_schema_valid_but_not_adapter_ready(self):
        validate_interface(self.interface)
        self.assertFalse(self.interface["adapter_ready"])
        self.assertFalse(self.interface["runtime_verified"])
        self.assertEqual(self.interface["axis_count"], 31)
        self.assertEqual(self.interface["kinematic_mode_count"], 5)

    def test_missing_endpoint_is_rejected(self):
        interface = copy.deepcopy(self.interface)
        del interface["endpoints"]["lowstate"]
        with self.assertRaisesRegex(ValueError, "missing endpoint: lowstate"):
            validate_interface(interface)

    def test_placeholder_source_declared_endpoint_is_rejected(self):
        interface = copy.deepcopy(self.interface)
        interface["endpoints"]["lowcmd"]["topic"] = "unknown"
        with self.assertRaisesRegex(ValueError, "placeholder endpoint topic: lowcmd"):
            validate_interface(interface)

    def test_adapter_ready_requires_runtime_verified_endpoints(self):
        interface = copy.deepcopy(self.interface)
        interface["adapter_ready"] = True
        with self.assertRaisesRegex(ValueError, "not runtime verified"):
            validate_interface(interface)

    def test_unsupported_transport_is_rejected(self):
        interface = copy.deepcopy(self.interface)
        interface["transport"] = "guessed_transport"
        with self.assertRaisesRegex(ValueError, "unsupported transport"):
            validate_interface(interface)

    def test_toml_matches_fixture_selection_and_endpoints(self):
        simulator = self.config["simulator"]
        self.assertEqual(self.config["adapter_ready"], self.interface["adapter_ready"])
        self.assertEqual(
            self.config["runtime_verified"],
            self.interface["runtime_verified"],
        )
        for key in ("transport", "namespace", "domain_id", "axis_count"):
            self.assertEqual(simulator[key], self.interface[key])
        self.assertEqual(
            simulator["kinematic_mode_count"],
            self.interface["kinematic_mode_count"],
        )
        for name in REQUIRED_ENDPOINTS:
            toml_endpoint = self.config["endpoints"][name]
            json_endpoint = self.interface["endpoints"][name]
            for key in ("status", "topic", "message_type", "qos_preset"):
                self.assertEqual(toml_endpoint[key], json_endpoint[key])
        for name in REQUIRED_SERVICE_ENDPOINTS:
            toml_endpoint = self.config["service_endpoints"][name]
            json_endpoint = self.interface["service_endpoints"][name]
            for key in ("status", "topic", "message_type", "qos_preset"):
                self.assertEqual(toml_endpoint[key], json_endpoint[key])
        for key in (
            "selection",
            "selected_path_status",
            "configuration_conflict",
            "selected_namespace",
            "conflicting_namespace",
            "other_snapshot_namespace",
            "other_snapshot_domain_id",
        ):
            self.assertEqual(self.config["source"][key], self.interface["source"][key])
        self.assertEqual(
            self.config["readiness"]["adapter_ready"],
            self.interface["readiness"]["adapter_ready"],
        )


if __name__ == "__main__":
    unittest.main()
