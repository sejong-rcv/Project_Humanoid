# Reproduce the IGRIS + GoPro setup

The local `../lerobot/` checkout is intentionally ignored by Project_Humanoid.
`lerobot-igris-gopro.patch` contains the complete source changes, including new files,
against upstream LeRobot commit `8b256a6c0d4769c3cc3e7e98f04940126398a391`.
It includes the existing IGRIS robot/teleoperator registration needed by GoPro recording,
the GoPro camera, letterboxing, tests, recording preview, and latency measurement scripts.
Camera recordings, datasets, virtual environments, and hardware-specific logs are not included.

## LeRobot: fresh checkout

Run from `igris/igris-lerobot` only if `lerobot/` does not already exist:

```bash
git clone https://github.com/huggingface/lerobot.git lerobot
git -C lerobot checkout --detach 8b256a6c0d4769c3cc3e7e98f04940126398a391
git -C lerobot apply --check ../patches/lerobot-igris-gopro.patch
git -C lerobot apply ../patches/lerobot-igris-gopro.patch
```

For an existing checkout, inspect `git status` and its base commit first. Do not apply
over local edits or reapply to this workstation's already-patched checkout.
Follow the parent README for Python 3.12, `uv`, DDS dependencies and `igris_ws.pth`.
The patch adds no new LeRobot dependencies. Then:

```bash
cd lerobot
uv run --no-sync python tests/cameras/test_gopro.py
uv run --no-sync python examples/igris/check_gopro.py --ip_address=172.28.170.51 --width=640 --height=480
uv run --no-sync python examples/igris/record_gopro_preview.py --ip-address=172.28.170.51
uv run --no-sync python examples/igris/measure_gopro_latency.py --ip-address=172.28.170.51
```

Replace the example USB IP with your camera's address. The marker display process uses
`/usr/bin/python3` with GUI OpenCV and ArUco support; LeRobot may use headless OpenCV.
The Rerun preview requires `rerun-sdk` (LeRobot `viz` extra) and a desktop display.

## gopro-webcam: installed SDK patch

Run with the Python interpreter used by the `gopro-webcam` entry point (this workstation:
`/usr/bin/python3`, open-gopro 0.19.8 and GUI OpenCV 4.14.0). OpenCV must expose
`CAP_PROP_N_THREADS` and its FFmpeg backend.

```bash
/usr/bin/python3 patches/apply_gopro_webcam_patch.py
/usr/bin/python3 patches/test_gopro_webcam.py
gopro-webcam
```

The installer checks the SDK version and patch applicability before changing the installed
file, handles the wheel's CRLF line endings, keeps `util.py.pre-low-latency.bak`, and detects
an already-applied patch. A package reinstall/update can overwrite this patch; recheck it.
The patch uses one FFmpeg decoding thread, bounds read timeout to 1 second, and joins the
reader before releasing capture to prevent the observed exit crash.

## Validation and limits

- LeRobot GoPro tests: 5 passed; GUI SDK decoder/cleanup test passed.
- Clean upstream checkout and original open-gopro 0.19.8 wheel: patch application tested.
- HERO13 H24.01.02.10.00, USB link 5Gbps, 640x480 letterboxed output, 300 marker samples:
  median 681ms before → 184ms after; p05/p95 659/702ms → 159/207ms.
- The only latency fix is FFmpeg decoder threads 16 → 1. 1080p remains ~30fps,
  including two connect/disconnect cycles. SDK viewer displayed 60 live frames and exited cleanly.
- Marker timing includes source display and approximately 0–50ms marker age; excludes final
  viewer scanout. The SDK viewer has the same decoder fix but was not separately timed.
- No robot motion or complete robot DDS recording was validated in this session.
- HERO13 may reject resolution selection: 720p/640x480 output is resized from default 1080p.
  On status=4/error=7 after USB reconnect, check camera USB/lens mode; the driver does not
  silently change lens settings.
