// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;

namespace PassthroughCameraSamples.ArucoDetection
{
    public enum ArucoDictionary
    {
        Dict4X4_50 = 0,
        Dict6X6_100 = 1
    }

    public static class ArucoNative
    {
        public const int CornerFloatsPerMarker = 8;
        public const int AxisPointFloatsPerMarker = 8;
        public const int PoseFloatsPerMarker = 6;
        private static bool s_loggedMissingPlugin;
        private static bool s_pluginUnavailable;
        private static readonly object s_nativeGate = new();

        public static string LastErrorMessage { get; private set; }

#if UNITY_ANDROID && !UNITY_EDITOR
        private const string DllName = "UnityOpenCV";

        [DllImport(DllName, EntryPoint = "UnityOpenCV_DetectArucoMarkers")]
        private static extern int DetectArucoMarkers(
            IntPtr rgba,
            int width,
            int height,
            int dictionary,
            int maxMarkers,
            [Out] int[] markerIds,
            [Out] float[] markerCorners);

        [DllImport(DllName, EntryPoint = "UnityOpenCV_DetectArucoMarkerPose")]
        private static extern int DetectArucoMarkerPose(
            IntPtr rgba,
            int width,
            int height,
            int dictionary,
            int targetMarkerId,
            float markerSizeMeters,
            float fx,
            float fy,
            float cx,
            float cy,
            float axisLengthMeters,
            [Out] float[] markerCorners,
            [Out] float[] axisPoints,
            [Out] float[] pose);

        [DllImport(DllName, EntryPoint = "UnityOpenCV_GetLastDiagnostic")]
        private static extern int GetLastDiagnosticNative(StringBuilder buffer, int bufferSize);
#endif

        public static bool TryDetectMarkers(
            Color32[] rgbaPixels,
            int width,
            int height,
            ArucoDictionary dictionary,
            int[] markerIds,
            float[] markerCorners,
            out int markerCount)
        {
            markerCount = 0;

            if (s_pluginUnavailable)
            {
                return false;
            }

            if (width <= 0 || height <= 0)
            {
                Debug.LogWarning("ArucoNative received an invalid image size.");
                return false;
            }

            if (rgbaPixels == null || rgbaPixels.Length < width * height)
            {
                Debug.LogWarning("ArucoNative received an invalid RGBA pixel buffer.");
                return false;
            }

            if (markerIds == null || markerIds.Length == 0)
            {
                Debug.LogWarning("ArucoNative requires a marker id output buffer.");
                return false;
            }

            if (markerCorners == null || markerCorners.Length < markerIds.Length * CornerFloatsPerMarker)
            {
                Debug.LogWarning("ArucoNative requires eight corner floats per marker.");
                return false;
            }

#if UNITY_ANDROID && !UNITY_EDITOR
            var handle = GCHandle.Alloc(rgbaPixels, GCHandleType.Pinned);
            try
            {
                LastErrorMessage = null;
                lock (s_nativeGate)
                {
                    markerCount = DetectArucoMarkers(
                        handle.AddrOfPinnedObject(),
                        width,
                        height,
                        (int)dictionary,
                        markerIds.Length,
                        markerIds,
                        markerCorners);
                }
                return markerCount >= 0;
            }
            catch (DllNotFoundException e)
            {
                LogMissingPluginOnce($"Aruco native plugin is missing: {e.Message}");
                markerCount = 0;
                return false;
            }
            catch (EntryPointNotFoundException e)
            {
                LogMissingPluginOnce($"Aruco native plugin entry point is missing: {e.Message}");
                markerCount = 0;
                return false;
            }
            finally
            {
                handle.Free();
            }
#else
            LastErrorMessage = "Aruco native plugin only runs in Android player builds.";
            return false;
#endif
        }

        public static bool TryDetectMarkerPose(
            Color32[] rgbaPixels,
            int width,
            int height,
            ArucoDictionary dictionary,
            int targetMarkerId,
            float markerSizeMeters,
            float fx,
            float fy,
            float cx,
            float cy,
            float axisLengthMeters,
            float[] markerCorners,
            float[] axisPoints,
            float[] pose)
        {
            // markerCorners/axisPoints are returned in Unity texture pixel coordinates.
            // pose[0..2] is Unity camera-local rvec, pose[3..5] is Unity camera-local tvec.
            if (s_pluginUnavailable)
            {
                return false;
            }

            if (width <= 0 || height <= 0 || markerSizeMeters <= 0f)
            {
                Debug.LogWarning("ArucoNative received invalid marker pose input dimensions.");
                return false;
            }

            if (rgbaPixels == null || rgbaPixels.Length < width * height)
            {
                Debug.LogWarning("ArucoNative received an invalid RGBA pixel buffer.");
                return false;
            }

            if (markerCorners == null || markerCorners.Length < CornerFloatsPerMarker ||
                axisPoints == null || axisPoints.Length < AxisPointFloatsPerMarker ||
                pose == null || pose.Length < PoseFloatsPerMarker)
            {
                Debug.LogWarning("ArucoNative received invalid marker pose output buffers.");
                return false;
            }

#if UNITY_ANDROID && !UNITY_EDITOR
            var handle = GCHandle.Alloc(rgbaPixels, GCHandleType.Pinned);
            try
            {
                LastErrorMessage = null;
                lock (s_nativeGate)
                {
                    var result = DetectArucoMarkerPose(
                        handle.AddrOfPinnedObject(),
                        width,
                        height,
                        (int)dictionary,
                        targetMarkerId,
                        markerSizeMeters,
                        fx,
                        fy,
                        cx,
                        cy,
                        axisLengthMeters,
                        markerCorners,
                        axisPoints,
                        pose);
                    return result == 1;
                }
            }
            catch (DllNotFoundException e)
            {
                LogMissingPluginOnce($"Aruco native plugin is missing: {e.Message}");
                return false;
            }
            catch (EntryPointNotFoundException e)
            {
                LogMissingPluginOnce($"Aruco native plugin entry point is missing: {e.Message}");
                return false;
            }
            finally
            {
                handle.Free();
            }
#else
            LastErrorMessage = "Aruco native plugin only runs in Android player builds.";
            return false;
#endif
        }

        public static string GetLastDiagnostic()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (s_pluginUnavailable)
            {
                return LastErrorMessage;
            }

            var buffer = new StringBuilder(512);
            try
            {
                lock (s_nativeGate)
                {
                    var length = GetLastDiagnosticNative(buffer, buffer.Capacity);
                    return length >= 0 ? buffer.ToString() : "UnityOpenCV diagnostic unavailable.";
                }
            }
            catch (DllNotFoundException e)
            {
                LogMissingPluginOnce($"Aruco native plugin is missing: {e.Message}");
                return LastErrorMessage;
            }
            catch (EntryPointNotFoundException e)
            {
                LogMissingPluginOnce($"Aruco native plugin entry point is missing: {e.Message}");
                return LastErrorMessage;
            }
#else
            return "Aruco native plugin only runs in Android player builds.";
#endif
        }

        private static void LogMissingPluginOnce(string message)
        {
            s_pluginUnavailable = true;
            LastErrorMessage = message;
            if (s_loggedMissingPlugin)
            {
                return;
            }

            Debug.LogWarning(message);
            s_loggedMissingPlugin = true;
        }
    }
}
