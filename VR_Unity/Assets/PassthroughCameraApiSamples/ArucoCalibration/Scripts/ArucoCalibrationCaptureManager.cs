// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Globalization;
using System.IO;
using Meta.XR;
using Meta.XR.Samples;
using Unity.Collections;
using UnityEngine;

namespace PassthroughCameraSamples.ArucoCalibration
{
    [MetaCodeSample("PassthroughCameraApiSamples-ArucoCalibration")]
    public class ArucoCalibrationCaptureManager : MonoBehaviour
    {
        [SerializeField] private PassthroughCameraAccess m_leftCameraAccess;
        [SerializeField] private PassthroughCameraAccess m_rightCameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private string m_captureDirectoryName = "ArucoCalibrationCaptures";
        [SerializeField] private bool m_saveRawRgba;

        private bool m_captureInProgress;
        private string m_captureRoot;
        private string m_sessionId;
        private string m_sessionDir;
        private int m_nextCaptureIndex = 1;
        private SessionMetadata m_sessionMetadata;
        private TextMesh m_statusText;
        private Coroutine m_clearStatusCoroutine;

        private void Awake()
        {
            m_leftCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Left, m_leftCameraAccess);
            m_rightCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Right, m_rightCameraAccess);
            m_captureRoot = Path.Combine(Application.persistentDataPath, m_captureDirectoryName);
            Directory.CreateDirectory(m_captureRoot);
            m_sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            m_sessionDir = Path.Combine(m_captureRoot, m_sessionId);
            Directory.CreateDirectory(m_sessionDir);
            m_sessionMetadata = new SessionMetadata
            {
                session_id = m_sessionId,
                started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                samples = Array.Empty<CaptureMetadata>()
            };
            WriteSessionFiles();
            CreateStatusText();
            Debug.Log($"Aruco calibration captures will be saved to: {m_sessionDir}");
        }

        private void Update()
        {
            if (m_captureInProgress)
            {
                return;
            }

            if (OVRInput.GetDown(OVRInput.RawButton.B) || OVRInput.GetDown(OVRInput.RawButton.Y))
            {
                StartCoroutine(CaptureSample());
            }
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType position, PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                configured.CameraPosition = position;
                return configured;
            }

            foreach (var cameraAccess in FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == position)
                {
                    return cameraAccess;
                }
            }

            var go = new GameObject($"ArucoCalibration{position}CameraAccess");
            go.SetActive(false);
            var created = go.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            created.CameraPosition = position;
            created.RequestedResolution = m_requestedResolution;
            created.MaxFramerate = m_maxFramerate;
            created.enabled = true;
            go.SetActive(true);
            return created;
        }

        private IEnumerator CaptureSample()
        {
            m_captureInProgress = true;
            ShowStatus("Saving...");

            while (!IsCameraReady(m_leftCameraAccess) || !IsCameraReady(m_rightCameraAccess))
            {
                yield return null;
            }

            var captureIndex = m_nextCaptureIndex++;
            var suffix = captureIndex.ToString("D3", CultureInfo.InvariantCulture);

            var metadata = new CaptureMetadata
            {
                capture_index = captureIndex,
                capture_id = $"{m_sessionId}_{suffix}",
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                head = ReadTransformPose("CenterEyeAnchor"),
                left_controller = ReadTransformPose("LeftControllerAnchor"),
                right_controller = ReadTransformPose("RightControllerAnchor"),
                left_camera = CaptureCamera(m_leftCameraAccess, m_sessionDir, "left", suffix),
                right_camera = CaptureCamera(m_rightCameraAccess, m_sessionDir, "right", suffix)
            };

            AppendSample(metadata);
            WriteSessionFiles();
            ShowStatus($"Saved\n#{suffix}", 2f);
            Debug.Log($"Saved ArUco calibration capture #{suffix}: {m_sessionDir}");

            m_captureInProgress = false;
        }

        private void CreateStatusText()
        {
            var centerEye = GameObject.Find("CenterEyeAnchor");
            if (centerEye == null)
            {
                return;
            }

            var go = new GameObject("ArucoCalibrationStatusText");
            go.transform.SetParent(centerEye.transform, false);
            go.transform.localPosition = new Vector3(0f, -0.22f, 1.1f);
            go.transform.localRotation = Quaternion.identity;
            go.transform.localScale = Vector3.one * 0.01f;

            m_statusText = go.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.MiddleCenter;
            m_statusText.alignment = TextAlignment.Center;
            m_statusText.fontSize = 48;
            m_statusText.color = Color.green;
            m_statusText.text = "";
        }

        private void ShowStatus(string message, float clearAfterSeconds = 0f)
        {
            if (m_statusText == null)
            {
                return;
            }

            m_statusText.text = message;
            if (m_clearStatusCoroutine != null)
            {
                StopCoroutine(m_clearStatusCoroutine);
            }
            if (clearAfterSeconds > 0f)
            {
                m_clearStatusCoroutine = StartCoroutine(ClearStatusAfter(clearAfterSeconds));
            }
        }

        private IEnumerator ClearStatusAfter(float seconds)
        {
            yield return new WaitForSeconds(seconds);
            if (m_statusText != null)
            {
                m_statusText.text = "";
            }
            m_clearStatusCoroutine = null;
        }

        private static bool IsCameraReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null && cameraAccess.enabled && cameraAccess.IsPlaying;
        }

        private CameraCaptureMetadata CaptureCamera(PassthroughCameraAccess cameraAccess, string captureDir, string label, string suffix)
        {
            var resolution = cameraAccess.CurrentResolution;
            var pixels = CopyPixels(cameraAccess.GetColors(), resolution.x * resolution.y);

            var rawFileName = string.Empty;
            if (m_saveRawRgba)
            {
                rawFileName = $"{label}_{suffix}.rgba";
                SaveRgba(Path.Combine(captureDir, rawFileName), pixels);
            }

            var pngFileName = $"{label}_{suffix}.png";
            SavePng(Path.Combine(captureDir, pngFileName), pixels, resolution.x, resolution.y);

            var pose = cameraAccess.GetCameraPose();
            var intrinsics = cameraAccess.Intrinsics;

            return new CameraCaptureMetadata
            {
                valid = true,
                image_png = pngFileName,
                image_rgba = rawFileName,
                timestamp = cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture),
                position = SerializableVector3.From(pose.position),
                rotation_xyzw = SerializableQuaternion.From(pose.rotation),
                resolution = SerializableVector2Int.From(resolution),
                focal_length = SerializableVector2.From(intrinsics.FocalLength),
                principal_point = SerializableVector2.From(intrinsics.PrincipalPoint),
                sensor_resolution = SerializableVector2Int.From(intrinsics.SensorResolution),
                lens_offset_position = SerializableVector3.From(intrinsics.LensOffset.position),
                lens_offset_rotation_xyzw = SerializableQuaternion.From(intrinsics.LensOffset.rotation)
            };
        }

        private static Color32[] CopyPixels(NativeArray<Color32> source, int pixelCount)
        {
            var pixels = new Color32[pixelCount];
            var copyCount = Mathf.Min(source.Length, pixelCount);
            for (var i = 0; i < copyCount; i++)
            {
                pixels[i] = source[i];
            }
            return pixels;
        }

        private static void SaveRgba(string path, Color32[] pixels)
        {
            var bytes = new byte[pixels.Length * 4];
            for (var i = 0; i < pixels.Length; i++)
            {
                var offset = i * 4;
                bytes[offset] = pixels[i].r;
                bytes[offset + 1] = pixels[i].g;
                bytes[offset + 2] = pixels[i].b;
                bytes[offset + 3] = pixels[i].a;
            }
            File.WriteAllBytes(path, bytes);
        }

        private static void SavePng(string path, Color32[] pixels, int width, int height)
        {
            var texture = new Texture2D(width, height, TextureFormat.RGBA32, false);
            texture.SetPixels32(pixels);
            texture.Apply(false);
            File.WriteAllBytes(path, texture.EncodeToPNG());
            Destroy(texture);
        }

        private static PoseMetadata ReadTransformPose(string objectName)
        {
            var go = GameObject.Find(objectName);
            if (go == null)
            {
                return new PoseMetadata { valid = false };
            }

            var transform = go.transform;
            return new PoseMetadata
            {
                valid = true,
                position = SerializableVector3.From(transform.position),
                rotation_xyzw = SerializableQuaternion.From(transform.rotation)
            };
        }

        private void AppendSample(CaptureMetadata sample)
        {
            var oldSamples = m_sessionMetadata.samples ?? Array.Empty<CaptureMetadata>();
            var newSamples = new CaptureMetadata[oldSamples.Length + 1];
            Array.Copy(oldSamples, newSamples, oldSamples.Length);
            newSamples[^1] = sample;
            m_sessionMetadata.samples = newSamples;
        }

        private void WriteSessionFiles()
        {
            File.WriteAllText(Path.Combine(m_sessionDir, "metadata.json"), JsonUtility.ToJson(m_sessionMetadata, true));
            File.WriteAllText(Path.Combine(m_sessionDir, "poses.txt"), BuildPoseText(m_sessionMetadata));
        }

        private static string BuildPoseText(SessionMetadata metadata)
        {
            var text = $"session_id: {metadata.session_id}\nstarted_utc: {metadata.started_utc}\n\n";
            foreach (var sample in metadata.samples ?? Array.Empty<CaptureMetadata>())
            {
                text += BuildPoseText(sample) + "\n";
            }
            return text;
        }

        private static string BuildPoseText(CaptureMetadata metadata)
        {
            return
                $"capture_index: {metadata.capture_index}\n" +
                $"capture_id: {metadata.capture_id}\n" +
                $"saved_utc: {metadata.saved_utc}\n" +
                FormatPose("head", metadata.head) +
                FormatPose("left_controller", metadata.left_controller) +
                FormatPose("right_controller", metadata.right_controller) +
                FormatCamera("left_camera", metadata.left_camera) +
                FormatCamera("right_camera", metadata.right_camera);
        }

        private static string FormatPose(string label, PoseMetadata pose)
        {
            return $"{label}.valid: {pose.valid}\n" +
                   $"{label}.position: {pose.position.x}, {pose.position.y}, {pose.position.z}\n" +
                   $"{label}.rotation_xyzw: {pose.rotation_xyzw.x}, {pose.rotation_xyzw.y}, {pose.rotation_xyzw.z}, {pose.rotation_xyzw.w}\n";
        }

        private static string FormatCamera(string label, CameraCaptureMetadata camera)
        {
            return FormatPose(label, camera) +
                   $"{label}.resolution: {camera.resolution.x}, {camera.resolution.y}\n" +
                   $"{label}.focal_length: {camera.focal_length.x}, {camera.focal_length.y}\n" +
                   $"{label}.principal_point: {camera.principal_point.x}, {camera.principal_point.y}\n";
        }

        [Serializable]
        private class SessionMetadata
        {
            public string session_id;
            public string started_utc;
            public CaptureMetadata[] samples;
        }

        [Serializable]
        private class CaptureMetadata
        {
            public int capture_index;
            public string capture_id;
            public float unity_time;
            public float realtime_since_startup;
            public string saved_utc;
            public PoseMetadata head;
            public PoseMetadata left_controller;
            public PoseMetadata right_controller;
            public CameraCaptureMetadata left_camera;
            public CameraCaptureMetadata right_camera;
        }

        [Serializable]
        private class PoseMetadata
        {
            public bool valid;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;
        }

        [Serializable]
        private class CameraCaptureMetadata : PoseMetadata
        {
            public string image_png;
            public string image_rgba;
            public string timestamp;
            public SerializableVector2Int resolution;
            public SerializableVector2 focal_length;
            public SerializableVector2 principal_point;
            public SerializableVector2Int sensor_resolution;
            public SerializableVector3 lens_offset_position;
            public SerializableQuaternion lens_offset_rotation_xyzw;
        }

        [Serializable]
        private struct SerializableVector2
        {
            public float x;
            public float y;

            public static SerializableVector2 From(Vector2 value) => new() { x = value.x, y = value.y };
        }

        [Serializable]
        private struct SerializableVector2Int
        {
            public int x;
            public int y;

            public static SerializableVector2Int From(Vector2Int value) => new() { x = value.x, y = value.y };
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value) => new() { x = value.x, y = value.y, z = value.z };
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(Quaternion value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z,
                w = value.w
            };
        }
    }
}
