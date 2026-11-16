"""Profile-to-transport freshness wiring; construct only, never connect DDS."""
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from igris_core import Robot


@pytest.mark.parametrize('name', ['ig17.hoist_object_qp.toml', 'ig17.walk_low_object_qp.toml'])
def test_real_profiles_keep_fast_joints_and_allow_slow_mode_packets(name):
    robot = Robot(config=Path(__file__).resolve().parents[1] / 'config' / name)
    backend = robot._backend
    assert not robot._connected
    xml = Path(__file__).resolve().parents[1] / 'config' / 'preview_tow3_ig17.xml'
    assert backend.cyclonedds_xml.resolve() == xml.resolve()
    assert backend.stale_after_s == .25
    assert backend.robotstate_stale_after_s == 2.
    assert backend.status_stale_after_s == 2.
    backend.clock = lambda: 100.
    backend._web = {}
    backend._low_at = 100. - .00023192004300653934
    backend._robot_at = 100. - .25262898998335004
    backend._web_at = 100. - .011116226902231574
    assert backend.snapshot()['fresh']
    assert backend._transport_fresh()
    backend._low_at = 99.7
    assert not backend.snapshot()['fresh']


def test_shared_dds_profile_uses_local_ethernet_and_discovery_peers():
    xml = Path(__file__).resolve().parents[1] / 'config' / 'preview_tow3_ig17.xml'
    domain = ET.parse(xml).getroot().find('Domain')
    interface = domain.find('General/Interfaces/NetworkInterface')
    assert interface.attrib == {'name': 'enp3s0', 'autodetermine': 'false'}
    assert {p.get('Address') for p in domain.findall('Discovery/Peers/Peer')} == {
        '192.168.50.247', '192.168.50.163'}
