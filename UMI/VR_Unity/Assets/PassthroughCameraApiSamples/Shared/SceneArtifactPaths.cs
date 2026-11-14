using System;
using System.IO;
using UnityEngine;

namespace PassthroughCameraSamples
{
    public static class SceneArtifactPaths
    {
        public const string MarkerBoard = "MarkerBoardCalibration";
        public const string Coordinate = "CoordinateCalibration";
        public const string UmiTrim = "UMICalibrationTrim";
        public const string UmiMarker = "UMIMarkerCalibration";
        public const string Collection = "DataCollection";

        public static string Root(string scene) => Path.Combine(Application.persistentDataPath, scene);

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void ImportLegacyArtifacts()
        {
            try
            {
                MigrateLegacy(Application.persistentDataPath);
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
            {
                Debug.LogError("Scene artifact migration failed; original files preserved: " + error.Message);
            }
        }

        public static void MigrateLegacy(string persistentRoot)
        {
            ImportBoard(persistentRoot);
            ImportCoordinate(persistentRoot);
            ImportFiles(persistentRoot, UmiTrim,
                ("UMICalibration1Trim/umi_calibration1_trim.json", "umi_calibration_trim.json"));
            ImportFiles(persistentRoot, UmiMarker,
                ("UMITrackerMarkerCalibration/right_umi_marker_calibration.json", "umi_marker_calibration_right.json"),
                ("UMITrackerMarkerCalibration/left_umi_marker_calibration.json", "umi_marker_calibration_left.json"));
            ImportFiles(persistentRoot, Collection,
                ("HmdIgrisTrajectory/marker_robot_placement.json", "data_collection_robot_placement.json"));
        }

        private static void ImportBoard(string persistentRoot)
        {
            var root = Path.Combine(persistentRoot, MarkerBoard);
            var marker = Path.Combine(root, "markerboard_calibration_legacy_import_v1.txt");
            if (File.Exists(marker)) return;
            var legacy = Path.Combine(persistentRoot, "TrackerMarkerCalibration");
            if (Directory.Exists(legacy))
                foreach (var directory in Directory.GetDirectories(legacy))
                {
                    var name = Path.GetFileName(directory);
                    var destination = Path.Combine(root, name.Replace("_mount_", "_calibration_"));
                    CopyMissing(Path.Combine(directory, "capture.json"),
                        Path.Combine(destination, "markerboard_calibration_capture.json"));
                    CopyMissing(Path.Combine(directory, "samples.json"),
                        Path.Combine(destination, "markerboard_calibration_samples.json"));
                    CopyMissing(Path.Combine(directory, "calibration.json"),
                        Path.Combine(destination, "markerboard_calibration.json"));
                }
            Complete(marker);
        }

        private static void ImportCoordinate(string persistentRoot)
        {
            var root = Path.Combine(persistentRoot, Coordinate);
            var marker = Path.Combine(root, "coordinate_calibration_legacy_import_v1.txt");
            if (File.Exists(marker)) return;
            var legacy = Path.Combine(persistentRoot, "TrackerMarkerCalibration");
            if (Directory.Exists(legacy))
                foreach (var directory in Directory.GetDirectories(legacy))
                {
                    var destination = Path.Combine(root,
                        Path.GetFileName(directory).Replace("_fixed_", "_registration_"));
                    CopyMissing(Path.Combine(directory, "fixed_marker.json"),
                        Path.Combine(destination, "coordinate_calibration_registration.json"));
                }
            CopyMissing(Path.Combine(legacy, "coordinate_rotation_trim.json"),
                Path.Combine(root, "coordinate_calibration_rotation_trim.json"));
            Complete(marker);
        }

        private static void ImportFiles(string persistentRoot, string scene,
            params (string Source, string Destination)[] files)
        {
            var root = Path.Combine(persistentRoot, scene);
            var prefix = scene switch
            {
                UmiTrim => "umi_calibration_trim",
                UmiMarker => "umi_marker_calibration",
                Collection => "data_collection",
                _ => throw new ArgumentException("Unsupported scene artifact family", nameof(scene))
            };
            var marker = Path.Combine(root, prefix + "_legacy_import_v1.txt");
            if (File.Exists(marker)) return;
            foreach (var file in files)
                CopyMissing(Path.Combine(persistentRoot, file.Source), Path.Combine(root, file.Destination));
            Complete(marker);
        }

        private static void CopyMissing(string source, string destination)
        {
            if (!File.Exists(source) || File.Exists(destination)) return;
            Directory.CreateDirectory(Path.GetDirectoryName(destination));
            var temporary = destination + ".importing";
            File.Copy(source, temporary, true);
            File.Move(temporary, destination);
        }

        private static void Complete(string marker)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(marker));
            var temporary = marker + ".importing";
            File.WriteAllText(temporary, "1");
            File.Move(temporary, marker);
        }
    }
}
