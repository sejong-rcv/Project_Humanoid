# Agent Instructions — Unity Passthrough Camera API Samples

Unity Quest passthrough-camera project focused on UMI/robot calibration and data collection. The five active scenes are `MarkerBoard Calibration`, `Coordinate Calibration`, `UMI Calibration Trim`, `UMI Marker Calibration`, and `Data Collection`, entered through `StartScene`. Their folders use the corresponding PascalCase names; JSON artifacts use snake_case. See `docs/SCENE_ARTIFACTS.md` for canonical paths, loading order, and legacy migration.

## Task-specific references

Select the references needed for setup, builds, version questions, or the component being changed:

- `ProjectSettings/ProjectVersion.txt` — Unity editor version
- `Packages/manifest.json` — Unity package versions
- `Assets/PassthroughCameraApiSamples/` — active scenes, shared scripts, and the `StartScene` menu
- `Assets/StreamingAssets/RobotMarkerCalibrationInputs/` — robot qpos and calibration inputs used by placement/streaming scenes
- `Tools/DataCollection/` — USB connection and ZMQ receive/debug helpers
- `Tools/OpenCVUnity/` — native OpenCV plugin build sources
- `LICENSE.txt` and `Assets/PassthroughCameraApiSamples/LICENSE.txt` — license terms

## Quest / Horizon-specific notes

- Requires **Quest 3 / 3S** — older Quest hardware does not expose passthrough camera frames.
- App needs the `horizonos.permission.HEADSET_CAMERA` permission and passthrough enabled in the project; do not strip these from the manifest.
- **XR Simulator does not support the Passthrough Camera API.** Test on a physical device or via Meta Horizon Link 2.1+; agents that try to verify in-editor will silently get nothing.
- Git LFS is used by this repo — run `git lfs install` before cloning.

# Meta Quest tooling

This is a Meta Quest / Horizon OS sample. The bespoke intro above is the source of truth for what this project is and how it's built — use it (and the files it points at) instead of restating facts from memory.

When the user asks anything about Quest device behavior, build / deploy / debug / capture flows, on-device performance, or Horizon OS APIs, reach for these tools instead of generic Unity answers:

- **`hzdb`** — Quest-aware ADB wrapper (device list, install / launch / stop, logs, screenshots, Perfetto traces, on-device docs search). Runnable directly: `npx -y @meta-quest/hzdb <subcommand>`. Per-client MCP config files are local developer setup, not required project assets.
- **Meta Quest Agentic Tools** — the full skill set, including Unity-specific skills: <https://github.com/meta-quest/agentic-tools>. Install per your client (Claude Code: `/plugin install meta-vr@meta-quest`; Gemini CLI: `gemini extensions install https://github.com/meta-quest/agentic-tools`; Cursor / VS Code: install the **Meta Horizon** extension from the Marketplace).

A few behavior expectations:

- **Use project evidence.** Consult `README.md` for setup questions and the relevant source files for component behavior; link the supporting file when explaining project-specific facts.
- **Use `hzdb` for device-side work.** Anything that touches an attached Quest (install, launch, logs, screenshot, capture, manifest inspection) goes through `hzdb`, not raw `adb`.
- **Check live Horizon OS docs before answering API questions.** `hzdb docs search "..."` queries the live docs; training data on Horizon OS APIs goes stale fast.
- **Don't fabricate SDK / engine versions.** If a version isn't visible in this repo's files, say so rather than guessing.
