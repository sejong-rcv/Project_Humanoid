"""Render stored QP results and every configured capsule; no dynamics replay."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .solver import TorsoQPIK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    solver = TorsoQPIK()
    model = solver.model
    model.vis.global_.offwidth = 840
    model.vis.global_.offheight = 760
    model.vis.headlight.ambient[:] = .55
    model.vis.headlight.diffuse[:] = .8
    for i in range(model.ngeom):
        if model.geom_group[i] == 1:
            model.geom_rgba[i, :3] = np.maximum(model.geom_rgba[i, :3], .52)
            model.geom_rgba[i, 3] = 1.
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[[1, 3]] = 1
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.17, 0, .08]
    camera.distance = 1.6
    camera.azimuth = 20
    camera.elevation = -12
    renderer = mujoco.Renderer(model, height=760, width=840)
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 23)
    small = ImageFont.truetype(font_path, 17)

    def render(q, targets, title, detail):
        solver.set_q(q)
        renderer.update_scene(solver.data, camera, option)
        for target, color in zip(targets, [[1., .25, .2, 1.], [1., .75, .1, 1.]]):
            geom = renderer.scene.geoms[renderer.scene.ngeom]
            renderer.scene.ngeom += 1
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, [.018]*3,
                               target[:3], np.eye(3).ravel(), np.array(color, dtype=np.float32))
        canvas = Image.new('RGB', (840, 850), '#101722')
        canvas.paste(Image.fromarray(renderer.render()), (0, 90))
        draw = ImageDraw.Draw(canvas)
        draw.text((22, 16), title, fill='#f3f6fc', font=font)
        draw.text((22, 52), detail, fill='#b6cce0', font=small)
        return canvas

    panels = []
    for key, title in [('stream_weighted', 'Torso QP / smooth tracking'),
                       ('torso_guarded', 'Torso target / collision constraint ON'),
                       ('torso_unguarded', 'Torso target / collision constraint OFF')]:
        with np.load(run/(key+'.npz')) as source:
            index = 600 if key.startswith('stream') else -1
            q, goals = source['q'][index], source['goals'][index]
            distance = source['distance_m'][index]*1000
            error = source['position_error_m'][index]*1000
        panels.append(render(q, goals, title, f'EE error {error:.1f} mm | capsule gap {distance:.1f} mm'))
    combined = Image.new('RGB', (2520, 902), '#101722')
    for i, panel in enumerate(panels):
        combined.paste(panel, (840*i, 0))
    ImageDraw.Draw(combined).text((24, 867), 'CYAN: all 7 approximate capsules / 17 checked pairs   |   RED + YELLOW: target positions   |   OFFLINE KINEMATICS ONLY', font=font, fill='#d3e8f8')
    combined.save(run/'comparison.png')
    with np.load(run/'stream_weighted.npz') as source:
        with imageio.get_writer(run/'tracking.mp4', fps=25, codec='libx264', quality=7, macro_block_size=2) as writer:
            for i in range(0, len(source['q']), 4):
                frame = render(source['q'][i], source['goals'][i], 'Torso QP / 100 Hz kinematic tracking',
                               f't = {i*.01:.2f} s | all capsule proxies shown | physical simulation steps = 0')
                writer.append_data(np.asarray(frame))
    renderer.close()
    print(run/'comparison.png')
    print(run/'tracking.mp4')


if __name__ == '__main__':
    main()
