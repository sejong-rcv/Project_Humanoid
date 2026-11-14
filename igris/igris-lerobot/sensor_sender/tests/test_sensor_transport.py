from pathlib import Path

import pytest

from sensor_transport import PROFILE, configure_sender_transport


def test_sender_default_does_not_change_domain_or_joint_transport(tmp_path, monkeypatch):
    import fcntl
    def wired_address(fd, request, interface_name):
        assert interface_name.rstrip(b'\0') == b'enp87s0'
        return bytes(20) + bytes([192, 168, 50, 247]) + bytes(232)
    monkeypatch.setattr(fcntl, 'ioctl', wired_address)
    interface = tmp_path / 'enp87s0'
    interface.mkdir()
    (interface / 'mtu').write_text('1500\n')
    env = {'ROS_DOMAIN_ID': '17', 'CYCLONEDDS_URI': 'file:///joint.xml'}
    assert configure_sender_transport(env, tmp_path) == PROFILE.resolve()
    assert env['ROS_DOMAIN_ID'] == '17' and env['CYCLONEDDS_URI'] == 'file:///joint.xml'
    assert env['FASTRTPS_DEFAULT_PROFILES_FILE'] == env['FASTDDS_DEFAULT_PROFILES_FILE'] == str(PROFILE.resolve())
    # A child process inherits the selected profile and applies the same validation.
    (interface / 'mtu').write_text('1280\n')
    with pytest.raises(ValueError, match='MTU'):
        configure_sender_transport(env.copy(), tmp_path)


def test_wrong_host_or_disabled_xml_cannot_silently_fall_back(tmp_path):
    (tmp_path / 'wlo1').mkdir()
    with pytest.raises(ValueError, match='enp87s0'):
        configure_sender_transport({}, tmp_path)
    with pytest.raises(ValueError, match='SKIP_DEFAULT_XML'):
        configure_sender_transport({'SKIP_DEFAULT_XML': '1'}, tmp_path)


def test_explicit_operator_profile_is_consistent_and_missing_profiles_fail(tmp_path):
    profile = tmp_path / 'custom.xml'
    profile.write_text('<dds/>')
    env = {'FASTDDS_DEFAULT_PROFILES_FILE': str(profile)}
    assert configure_sender_transport(env, tmp_path) == profile
    assert env['FASTRTPS_DEFAULT_PROFILES_FILE'] == str(profile)
    with pytest.raises(ValueError, match='Conflicting'):
        configure_sender_transport({**env, 'FASTRTPS_DEFAULT_PROFILES_FILE': '/another.xml'}, tmp_path)
    with pytest.raises(FileNotFoundError):
        configure_sender_transport({'FASTRTPS_DEFAULT_PROFILES_FILE': '/missing.xml'}, tmp_path)
    other = {'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp'}
    assert configure_sender_transport(other, tmp_path) is None
    assert other == {'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp'}


def test_sender_does_not_start_before_wired_ipv4_exists(tmp_path, monkeypatch):
    import fcntl
    import errno
    interface = tmp_path / 'enp87s0'
    interface.mkdir()
    (interface / 'mtu').write_text('1500\n')
    def no_address(*args):
        raise OSError(errno.EADDRNOTAVAIL, 'No IPv4 address yet')
    monkeypatch.setattr(fcntl, 'ioctl', no_address)
    env = {}
    with pytest.raises(ValueError, match='IPv4'):
        configure_sender_transport(env, tmp_path)
    assert 'FASTRTPS_DEFAULT_PROFILES_FILE' not in env
    monkeypatch.setattr(fcntl, 'ioctl', lambda *args: bytes(256))
    with pytest.raises(ValueError, match='IPv4'):
        configure_sender_transport(env, tmp_path)


def test_default_xml_only_advertises_wired_and_loopback():
    import xml.etree.ElementTree as ET
    ns = {'d': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
    root = ET.parse(PROFILE).getroot()
    assert [node.text for node in root.findall('.//d:interfaceWhiteList/d:interface', ns)] == ['enp87s0', 'lo']
    assert root.find('.//d:useBuiltinTransports', ns).text == 'false'
    transports = {node.text for node in root.findall('.//d:transport_descriptor/d:transport_id', ns)}
    assert {node.text for node in root.findall('.//d:userTransports/d:transport_id', ns)} == transports
