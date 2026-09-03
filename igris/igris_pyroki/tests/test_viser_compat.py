from __future__ import annotations

import unittest


class _Mesh:
    opacity = None


class _LegacyViserUrdf:
    def __init__(self, target, urdf, *, root_node_name, mesh_color_override):
        if len(mesh_color_override) != 3:
            raise AssertionError("legacy Viser requires RGB")
        self.color = mesh_color_override
        self._meshes = [_Mesh(), _Mesh()]


class ViserCompatibilityTest(unittest.TestCase):
    def test_resolve_viser_port_rejects_out_of_range_values(self) -> None:
        from igris_pyroki.gui._viser_compat import resolve_viser_port

        for value in (-1, 65536):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "port"):
                    resolve_viser_port(value)

    def test_resolve_viser_port_preserves_explicit_port(self) -> None:
        from igris_pyroki.gui._viser_compat import resolve_viser_port

        self.assertEqual(resolve_viser_port(8090), 8090)

    def test_rgba_is_split_into_legacy_rgb_and_mesh_opacity(self) -> None:
        from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba

        value = viser_urdf_with_rgba(
            _LegacyViserUrdf,
            object(),
            object(),
            root_node_name="/robot",
            rgba=(210, 210, 210, 0.32),
        )

        self.assertEqual(value.color, (210, 210, 210))
        self.assertEqual([mesh.opacity for mesh in value._meshes], [0.32, 0.32])


if __name__ == "__main__":
    unittest.main()
