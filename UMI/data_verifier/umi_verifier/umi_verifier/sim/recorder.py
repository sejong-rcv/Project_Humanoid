"""Isaac Sim 전용 — Isaac python(~/isaacsim/python.sh)에서만 import 가능.

고정 카메라(scene 부감: position=(1.8,1.2,1.6), look_at=(0.75,0,0.8))의 RGB 프레임을
omni.replicator.core 로 캡처해 PNG 시퀀스로 저장하고, ffmpeg 로 episodes/{id}.mp4 를
만든다. verify_dataset.py(Task 13)가 --record 일 때 lazy import 해
`.start(episode_id)` / `.capture()`(프레임마다) / `.finish()` 순서로 호출한다.

call-cadence 주의(브리프 스켈레톤과의 차이, 실제 배선 확인 결과):
    for fr, ik in zip(frames, iks):
        snaps += rc.step_frame(fr, ik)   # 프레임당 물리 서브스텝 n회(120Hz/소스fps)
        recorder.capture()               # 프레임당 "1회" — 물리 서브스텝마다가 아님!
브리프 스켈레톤은 capture() 가 120Hz 물리 스텝마다 불린다고 가정해 매 8번째 호출만
저장했지만, 실제로는 소스 궤적 프레임(합성/lerobot 모두 통상 30Hz)당 1회만 불린다.
따라서 데시메이션은 물리 dt 가 아니라 이 실제 호출율(source_hz) 기준으로 계산한다.

렌더링은 검증 판정에 영향을 주면 안 되므로(--record 유무가 물리를 바꾸면 안 됨) 물리를
진행시키는 world.step() 대신 World.instance().render() 를 쓴다. SimulationContext.render()
구현(isaacsim.core.api)은 /app/player/playSimulations 를 잠깐 꺼서 app.update() 동안 물리
스텝 없이 1프레임만 렌더한 뒤 복원한다 — 즉 물리 스텝 카운트를 건드리지 않는 렌더 전용 훅이다.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np


class EpisodeRecorder:
    def __init__(self, cfg, out_dir, hz=15.0, source_hz=30.0):
        import omni.usd
        import omni.replicator.core as rep
        from pxr import UsdLux

        self._rep = rep
        self._hz = hz

        # 헤드리스 Isaac Sim 은 기본 조명이 없다 — 조명 없이는 프레임이 완전히 검게 나온다.
        # 검증 씬(scene.py)엔 조명이 없으므로 레코더가 최소 조명을 직접 추가한다.
        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath("/World/RecorderDomeLight").IsValid():
            dome = UsdLux.DomeLight.Define(stage, "/World/RecorderDomeLight")
            dome.CreateIntensityAttr(400.0)
            sun = UsdLux.DistantLight.Define(stage, "/World/RecorderSun")
            sun.CreateIntensityAttr(1500.0)

        cam = rep.create.camera(position=(1.8, 1.2, 1.6), look_at=(0.75, 0.0, 0.8))
        rp = rep.create.render_product(cam, (960, 720))
        self._annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self._annot.attach(rp)

        # capture() 는 소스 프레임(≈source_hz)마다 1회 불린다(위 docstring) — 물리 dt 기준 아님.
        self._every = max(1, int(round(source_hz / hz)))
        self._out = Path(out_dir) / "episodes"
        self._n = 0
        self._dir = None
        self._eid = None
        self._warmed = False

    def start(self, episode_id):
        self._eid = episode_id
        self._dir = self._out / f"_frames_{episode_id}"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._n = 0
        if not self._warmed:
            # 렌더 파이프라인/render product 초기 워밍업 — 첫 몇 프레임은 비어 있을 수 있다.
            from isaacsim.core.api import World
            world = World.instance()
            for _ in range(5):
                world.render()
            self._warmed = True

    def capture(self):
        self._n += 1
        if self._n % self._every:
            return
        from PIL import Image
        from isaacsim.core.api import World
        world = World.instance()
        # render() 는 물리 스텝을 진행하지 않는다(playSimulations 일시 off) — 판정 비perturb 보장.
        # 렌더 파이프라인 지연을 줄이려 2회 호출.
        world.render()
        world.render()
        data = self._annot.get_data()
        if data is None or getattr(data, "size", 0) == 0:
            return
        img = np.asarray(data)[..., :3].astype(np.uint8)
        Image.fromarray(img).save(self._dir / f"{self._n:07d}.png")

    def finish(self):
        mp4 = self._out / f"{self._eid}.mp4"
        if shutil.which("ffmpeg") is None:
            print(f"[recorder] ffmpeg not found on PATH — leaving PNG frames in {self._dir}",
                  flush=True)
            return
        r = subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(self._hz),
             "-pattern_type", "glob", "-i", str(self._dir / "*.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
            check=False, capture_output=True)
        if r.returncode != 0 or not mp4.exists():
            print(f"[recorder] ffmpeg encode failed for {self._eid} (rc={r.returncode}): "
                  f"{r.stderr.decode(errors='replace')[-1500:]}", flush=True)
            return
        for p in self._dir.glob("*.png"):
            p.unlink()
        self._dir.rmdir()
