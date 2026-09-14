# VIVE tracker visualization in HmdIgrisTrajectory

Open `Assets/PassthroughCameraApiSamples/HmdIgrisTrajectory/HmdIgrisTrajectory.unity`.
The scene manager connects a background NetMQ SUB to `tcp://223.195.39.197:5555`.
Change `Vive Tracker Endpoint` on the manager if the sender changes. No SteamVR
installation is required on Quest. Existing HMD/controller publishing is unchanged.

Each fresh, connected, valid tracker gets an official VIVE Tracker 3.0 mesh,
serial label and 14 cm RGB axes (Unity local +X red, +Y green, +Z blue).
Runtime hierarchy: manager / `ViveTrackingOrigin (unaligned preview)` /
`ViveTracker <serial>` / mesh, +X, +Y, +Z, SerialLabel.
Missing/invalid/disconnected trackers disappear; the entire visual disappears
after the configurable receive timeout (default one second). Reception resumes
automatically. All trackers are updated from the same immutable message snapshot.

## Frames and placement

`SteamVrPoses` retains the received position and XYZW quaternion. `ToUnityPose`
reflects Z: position `(x,y,-z)`, quaternion `(-x,-y,z,w)` (normalized).
Both conversions use the same basis; no UMI, robot transform, or side swap is applied.

On the first valid frame, the centroid is placed 1.2 m ahead and 0.2 m below the
current head, using head yaw only. This single rigid display transform then stays
fixed: raw relative positions, metric distances, rotations, and subsequent motion
are preserved. A changed stream ID or tracking origin resets it. This is explicitly
an **unaligned preview**, not registration to the physical room. Re-enter the scene
to place it in front again. Move the runtime origin in the Editor if needed.
Physical overlay requires a separately measured SteamVR-to-Quest transform.

The mesh has its own child transform. Its physical mounting/origin alignment is not
calibrated; do not change the raw tracking quaternion to correct a mesh offset.

## Verification

Unity menu `Tools > HMD Igris > Verify VIVE Visualization` runs checks in a preview
copy of this actual scene, loading assets through this project's AssetDatabase.
It does not enter Play Mode, save scenes, or start robot/controller publishers.
Checks cover raw/converted poses, actual manager wiring, two live ZMQ fixture
trackers, invalid/missing/stale/restart cases, and the configured LAN sender.
Captures and results are written under `Temp/ViveVisualizationChecks/`.

On Quest, rebuild/install the app, enter HmdIgrisTrajectory, face the desired preview
location and check `VIVE LIVE` and `VIVE preview: N axes + mesh (unaligned)`.
Move/rotate each tracker and then interrupt tracking/network to check disappearance.
Editor verification is not an APK build or Quest stereo/physical-alignment check.
