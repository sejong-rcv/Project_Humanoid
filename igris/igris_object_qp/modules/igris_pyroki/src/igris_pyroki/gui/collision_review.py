"""Mesh-coverage overlay for the existing sphere editor; no command transport."""
import json

import numpy as np

from igris_pyroki.collision_mesh_fit import REFIT_LINKS, load_link_mesh, mesh_surface_points, sphere_clearances
from igris_pyroki.solver import COLLISION_SPHERES


class MeshCoverageOverlay:
    """Audit the editable envelope, including changes not yet applied to IK."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.samples = {name: mesh_surface_points(load_link_mesh(name)) for name in REFIT_LINKS}
        self.frames, self.clouds, self.original = {}, {}, []
        self.stats = {}
        self._key = None
        with viewer.server.gui.add_folder('Mesh coverage review', expand_by_default=True):
            viewer.server.gui.add_markdown(
                '**Teal**: edited spheres · **Magenta dots**: uncovered mesh samples · '
                '**Grey**: original spheres. Coverage does not prove physical safety; '
                'the convex fit can overestimate concave geometry.')
            self.show_missing = viewer.server.gui.add_checkbox('Show uncovered samples', initial_value=True)
            self.show_original = viewer.server.gui.add_checkbox('Show original spheres', initial_value=False)
            self.focus_links = viewer.server.gui.add_checkbox('Only torso / upper-arm spheres', initial_value=True)
            self.status = viewer.server.gui.add_text('Coverage (pending edits)', 'waiting', disabled=True)
        for name in REFIT_LINKS:
            path = f'/igris/mesh_coverage/{name}'
            self.frames[name] = viewer.server.scene.add_frame(path, show_axes=False)
            self.clouds[name] = viewer.server.scene.add_point_cloud(path+'/missing',
                points=np.zeros((1, 3), dtype=np.float32), colors=(255, 0, 210), point_size=.003)
            for i, (center, radius) in enumerate(zip(COLLISION_SPHERES[name]['centers'], COLLISION_SPHERES[name]['radii'])):
                self.original.append(viewer.server.scene.add_icosphere(path+f'/original_{i}',
                    radius=radius, position=center, color=(145, 145, 145), wireframe=True, visible=False))

    def refresh(self, configuration):
        viewer = self.viewer
        with viewer._collision_editor_lock:
            model = viewer.collision_envelope.to_pyroki()
            key = json.dumps(model, sort_keys=True)
            if key != self._key:
                for name, points in self.samples.items():
                    gaps = sphere_clearances(points, model.get(name, {'centers': [], 'radii': []}))
                    missing = gaps > 1e-8
                    self.stats[name] = dict(uncovered=int(missing.sum()), total=len(points),
                                            max_gap_m=float(max(0, gaps.max())))
                    self.clouds[name].points = (points[missing] if missing.any() else np.zeros((1, 3))).astype(np.float32)
                self.status.value = ' | '.join(f'{n}: {v["uncovered"]}/{v["total"]} missing, gap={v["max_gap_m"]*1000:.1f} mm'
                                              for n, v in self.stats.items())
                self._key = key
            fk = np.asarray(viewer.approach_ik.robot.forward_kinematics(viewer.approach_ik.to_pyroki(configuration)))
            for name in REFIT_LINKS:
                pose = fk[viewer.approach_ik.robot.links.names.index(name)]
                self.frames[name].wxyz, self.frames[name].position = pose[:4], pose[4:]
                self.clouds[name].visible = bool(self.show_missing.value and self.stats[name]['uncovered'])
            for handle in self.original:
                handle.visible = bool(self.show_original.value)
            for handle, sid in viewer.collision_spheres:
                selected = viewer.collision_envelope.sphere(sid).link_name in REFIT_LINKS
                handle.color = (0, 170, 170) if selected else (145, 145, 145)
                handle.visible = bool(viewer.show_collision_spheres.value and (selected or not self.focus_links.value))
