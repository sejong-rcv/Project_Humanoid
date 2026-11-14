using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckSceneArtifactMigration()
    {
        var root = Path.Combine(Output, "migration-" + Guid.NewGuid().ToString("N"));
        try
        {
            var result = new MarkerBoardCalibrationResult
            {
                MarkerFromWorldAnker = new Pose(new Vector3(0.04f, -0.02f, 0.08f), Quaternion.Euler(7, 21, -9)),
                QuestFromSteamVr = new Pose(new Vector3(1, 2, 3), Quaternion.Euler(2, 35, 1)),
                PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f,
                MaxPositionErrorMeters = 0.002f, MaxRotationErrorDegrees = 0.2f, ExcitationRatio = 0.3
            };
            var samples = new[] { new MarkerBoardCalibrationPosePair(Pose.identity, Pose.identity, 1, 2, "fixture") };
            var legacyBoard = Path.Combine(root, "TrackerMarkerCalibration");
            var mountPath = MarkerBoardCalibrationStore.SaveMount(legacyBoard, result,
                TestSerial, "stream-a", "standing", samples);
            Require(MarkerBoardCalibrationStore.LoadLatestMount(legacyBoard, out var mount, out _),
                "Migration fixture has a valid mount");
            var fixedPose = new Pose(new Vector3(-1, 0.5f, 2), Quaternion.Euler(-4, 19, 3));
            var fixedPath = MarkerBoardCalibrationStore.SaveFixedMarker(legacyBoard, mount,
                fixedPose, "stream-a", "standing");
            var capturePath = MarkerBoardCalibrationStore.SaveCapture(legacyBoard,
                TestSerial, "stream-a", "standing", samples, "fixture");
            MarkerBoardCalibrationStore.SaveRotationTrim(legacyBoard, mount, new Vector3(1, 2, 3));
            LegacyArtifact(capturePath, "capture.json", "tracker_marker_capture");
            var mountDirectory = Path.GetDirectoryName(mountPath);
            LegacyArtifact(mountPath, "calibration.json", "tracker_marker_mount");
            File.Move(Path.Combine(mountDirectory, "markerboard_calibration_samples.json"),
                Path.Combine(mountDirectory, "samples.json"));
            Directory.Move(mountDirectory, mountDirectory.Replace("_calibration_", "_mount_"));
            LegacyArtifact(fixedPath, "fixed_marker.json", "tracker_marker_fixed");
            var fixedDirectory = Path.GetDirectoryName(fixedPath);
            Directory.Move(fixedDirectory, fixedDirectory.Replace("_registration_", "_fixed_"));
            LegacyArtifact(Path.Combine(legacyBoard, MarkerBoardCalibrationStore.RotationTrimFileName),
                "coordinate_rotation_trim.json", "coordinate_rotation_trim");

            var trim = new UmiCalibrationTrimSet();
            trim.Right.TranslationMeters = new Vector3(0.01f, -0.02f, 0.03f);
            trim.Right.RotationDegrees = new Vector3(13, 39, 8);
            trim.Left.TranslationMeters = new Vector3(-0.04f, 0.05f, -0.06f);
            trim.Left.RotationDegrees = new Vector3(-13, 28, 0);
            var trimPath = UmiCalibrationTrimStore.Save(Path.Combine(root, "UMICalibration1Trim"), trim);
            var trimData = JObject.Parse(File.ReadAllText(trimPath));
            trimData["base_resource"] = UmiCalibrationTrimBaseLoader.LegacyResourcePath;
            File.WriteAllText(trimPath, trimData.ToString());
            LegacyArtifact(trimPath, "umi_calibration1_trim.json", "umi_calibration1_pose_trim");
            var legacyUmi = Path.Combine(root, "UMITrackerMarkerCalibration");
            foreach (var role in new[] { "RightUMI", "LeftUMI" })
                LegacyArtifact(UmiMarkerCalibrationStore.Save(legacyUmi, role, role + "-serial",
                        "stream-a", "standing", result, samples),
                    role == "RightUMI" ? "right_umi_marker_calibration.json" : "left_umi_marker_calibration.json",
                    "umi_tracker_marker_mount");
            var legacyCollection = Path.Combine(root, "HmdIgrisTrajectory");
            DataCollectionRobotPlacementStore.Save(legacyCollection, fixedPose);
            LegacyArtifact(Path.Combine(legacyCollection, "data_collection_robot_placement.json"),
                "marker_robot_placement.json", "hmd_igris_marker_pelvis");
            var originals = Directory.GetFiles(root, "*.json", SearchOption.AllDirectories)
                .ToDictionary(path => path, File.ReadAllBytes);

            SceneArtifactPaths.MigrateLegacy(root);

            var board = Path.Combine(root, SceneArtifactPaths.MarkerBoard);
            var coordinate = Path.Combine(root, SceneArtifactPaths.Coordinate);
            Require(MarkerBoardCalibrationStore.LoadLatestMount(board, out var loadedMount, out _) &&
                    loadedMount.MountId == mount.MountId && PoseNear(loadedMount.MarkerFromWorldAnker,
                        result.MarkerFromWorldAnker), "Migrated mount keeps its identity and transform");
            Require(MarkerBoardCalibrationStore.TryLoadFixedMarker(coordinate, loadedMount, out var registered, out _) &&
                    PoseNear(registered.SteamVrFromMarker, fixedPose), "Separate coordinate root retains matching registration");
            var alignment = new CoordinateCalibrationAlignment();
            alignment.LoadLatest(board, coordinate);
            Require(alignment.HasMount && alignment.HasFixedMarker && alignment.HasRotationTrim &&
                    alignment.RotationAdjustmentDegrees == new Vector3(1, 2, 3),
                "Alignment reads board input and coordinate registration/trim from separate roots");
            var otherMount = new MarkerBoardCalibrationRecord
            {
                MountId = "another-mount", TrackerSerial = loadedMount.TrackerSerial,
                MarkerFromWorldAnker = loadedMount.MarkerFromWorldAnker
            };
            Require(!MarkerBoardCalibrationStore.TryLoadRotationTrim(coordinate, otherMount, out _),
                "Migrated rotation trim cannot attach to another board mount ID");
            Require(!MarkerBoardCalibrationStore.TryLoadFixedMarker(board, loadedMount, out _, out _),
                "Board root contains no coordinate registration");
            var trimRoot = Path.Combine(root, SceneArtifactPaths.UmiTrim);
            Require(UmiCalibrationTrimStore.TryLoad(trimRoot, out var loadedTrim, out _) &&
                    loadedTrim.Right.TranslationMeters == trim.Right.TranslationMeters &&
                    loadedTrim.Left.RotationDegrees == trim.Left.RotationDegrees,
                "Legacy trim metadata loads after the packaged resource is renamed");
            Require(UmiCalibrationTrimBaseLoader.TryLoad(Resources.Load<TextAsset>(UmiCalibrationTrimBaseLoader.ResourcePath),
                    out var rightBase, out var leftBase, out _), "Renamed packaged base resource loads");
            Require(PoseNear(UmiCalibrationTrimStore.Apply(rightBase, loadedTrim.Right).TrackerFromMarker,
                        UmiCalibrationTrimStore.Apply(rightBase, trim.Right).TrackerFromMarker) &&
                    PoseNear(UmiCalibrationTrimStore.Apply(leftBase, loadedTrim.Left).TrackerFromMarker,
                        UmiCalibrationTrimStore.Apply(leftBase, trim.Left).TrackerFromMarker),
                "Migration preserves both final EE poses used by Trim and Data Collection");
            foreach (var role in new[] { "RightUMI", "LeftUMI" })
                Require(UmiMarkerCalibrationStore.TryLoad(Path.Combine(root, SceneArtifactPaths.UmiMarker),
                        role, out var record, out _) && record.TrackerSerial == role + "-serial" &&
                        PoseNear(record.MarkerFromTracker, result.MarkerFromWorldAnker),
                    "Migrated marker calibration retains role, serial and pose: " + role);
            var collection = Path.Combine(root, SceneArtifactPaths.Collection);
            Require(DataCollectionRobotPlacementStore.TryLoad(collection, out var placement, out _) &&
                    PoseNear(placement, fixedPose), "Legacy robot placement loads from canonical root");
            Require(originals.All(pair => File.ReadAllBytes(pair.Key).SequenceEqual(pair.Value)),
                "Migration leaves every legacy JSON byte unchanged");
            var migrated = Directory.GetFiles(root, "*", SearchOption.AllDirectories)
                .ToDictionary(path => path, File.ReadAllBytes);
            SceneArtifactPaths.MigrateLegacy(root);
            Require(migrated.Count == Directory.GetFiles(root, "*", SearchOption.AllDirectories).Length &&
                    migrated.All(pair => File.ReadAllBytes(pair.Key).SequenceEqual(pair.Value)),
                "Repeated migration changes no files");
            DataCollectionRobotPlacementStore.Delete(collection);
            SceneArtifactPaths.MigrateLegacy(root);
            Require(!DataCollectionRobotPlacementStore.TryLoad(collection, out _, out _),
                "Placement reset survives restart without resurrecting preserved legacy data");
            var currentTrimPath = UmiCalibrationTrimStore.Save(trimRoot, loadedTrim);
            var currentTrim = JObject.Parse(File.ReadAllText(currentTrimPath));
            Require(Path.GetFileName(currentTrimPath) == "umi_calibration_trim.json" &&
                    (string)currentTrim["record_kind"] == "umi_calibration_trim" &&
                    (string)currentTrim["base_resource"] == "UMICalibrationTrim/umi_calibration_trim_base",
                "New trim saves emit only canonical storage metadata");
            File.WriteAllText(loadedMount.FilePath, "{invalid");
            SceneArtifactPaths.MigrateLegacy(root);
            Require(!MarkerBoardCalibrationStore.LoadLatestMount(board, out _, out var invalidStatus) &&
                    invalidStatus.Contains("invalid"), "Invalid canonical mount never falls back to preserved legacy data");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static void CheckMigrationRetryAndPrecedence()
    {
        var root = Path.Combine(Output, "migration-retry-" + Guid.NewGuid().ToString("N"));
        try
        {
            var legacy = Path.Combine(root, "UMICalibration1Trim");
            Directory.CreateDirectory(legacy);
            File.WriteAllText(Path.Combine(legacy, "umi_calibration1_trim.json"), "legacy-value");
            var target = Path.Combine(root, "UMICalibrationTrim", "umi_calibration_trim.json");
            Directory.CreateDirectory(target + ".importing");
            var failed = false;
            try { SceneArtifactPaths.MigrateLegacy(root); }
            catch (IOException) { failed = true; }
            catch (UnauthorizedAccessException) { failed = true; }
            Require(failed && !File.Exists(Path.Combine(root, "UMICalibrationTrim",
                    "umi_calibration_trim_legacy_import_v1.txt")), "Interrupted import is not marked complete");
            Directory.Delete(target + ".importing");
            File.WriteAllText(target + ".importing", "partial-copy");
            SceneArtifactPaths.MigrateLegacy(root);
            Require(File.ReadAllText(target) == "legacy-value", "Retry replaces interrupted temporary copy");
            File.Delete(Path.Combine(root, "UMICalibrationTrim", "umi_calibration_trim_legacy_import_v1.txt"));
            File.WriteAllText(target, "canonical-newer-value");
            SceneArtifactPaths.MigrateLegacy(root);
            Require(File.ReadAllText(target) == "canonical-newer-value", "Existing canonical value wins during resumed import");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static void LegacyArtifact(string path, string filename, string kind)
    {
        var data = JObject.Parse(File.ReadAllText(path));
        data["record_kind"] = kind;
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(path), filename), data.ToString());
        File.Delete(path);
    }
}
