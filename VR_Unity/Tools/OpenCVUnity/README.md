# OpenCV Unity Bridge

This folder holds the native bridge source for using OpenCV ArUco detection from the Unity Quest app.

The Unity project loads Android native plugins from:

```text
Assets/Plugins/Android/arm64-v8a/
```

Expected runtime library name:

```text
libUnityOpenCV.so
```

Build the Unity bridge after preparing an OpenCV Android SDK that includes ArUco:

```bash
OPENCV_ANDROID_SDK=/path/to/OpenCV-android-sdk ./Tools/OpenCVUnity/build_android.sh
```

The script uses Unity 6000.0.61f1's bundled Android NDK and CMake, then copies the resulting `libUnityOpenCV.so` into `Assets/Plugins/Android/arm64-v8a/`.

`libUnityOpenCV.so` must export:

```cpp
UnityOpenCV_DetectArucoMarkers(...)
```

The C# side is:

```text
Assets/PassthroughCameraApiSamples/ArucoDetection/Scripts/ArucoNative.cs
```

Keep the C# boundary simple: pass RGBA pixels, width, height, output id buffer, and output corner buffer. Do not expose OpenCV C++ types to Unity.
