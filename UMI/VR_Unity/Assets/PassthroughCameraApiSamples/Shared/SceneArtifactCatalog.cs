using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;

namespace PassthroughCameraSamples
{
    public sealed class SceneArtifactEntry
    {
        public string Path;
        public string Title;
        public string Detail;
        public string Description;
        public string Error;
        public bool Current;
    }

    public sealed class SceneArtifactGroup
    {
        public string Title;
        public string Root;
        public string FileName;
        public string ProducerScene;
        public string MissingResultMessage => "No saved results yet. Close this panel, then create and save a result in " + ProducerScene + ".";
        public string Hint;
        public bool Sessions;
        public bool AllowDefault;
        public bool ReadOnly;
        public Func<string, string> Validate;
        public Action Reload;
        public Func<string> Notice;

        public List<SceneArtifactEntry> Entries()
        {
            string selected;
            try { selected = SceneArtifactSelection.Read(Root, FileName); }
            catch (Exception error) when (Expected(error)) { selected = "@unavailable"; }
            var entries = new List<SceneArtifactEntry>();
            if (!ReadOnly)
            {
                var latest = SceneArtifactSelection.LatestFiles(Root, FileName, Sessions).FirstOrDefault();
                entries.Add(new SceneArtifactEntry { Title = "Latest saved", Path = null,
                    Detail = "Follow the latest saved result", Current = selected == null,
                    Error = latest == null ? MissingResultMessage : Validate(latest) });
                if (AllowDefault) entries.Add(new SceneArtifactEntry { Title = "Use default", Path = SceneArtifactSelection.Default,
                    Detail = "Use the original values without a saved adjustment", Current = selected == SceneArtifactSelection.Default });
            }
            var files = SceneArtifactSelection.Files(Root, FileName);
            var rootFile = System.IO.Path.Combine(Root, FileName);
            foreach (var file in files)
            {
                var entry = new SceneArtifactEntry { Path = file, Current = selected != null && selected != SceneArtifactSelection.Default &&
                    System.IO.Path.GetFullPath(file) == System.IO.Path.GetFullPath(selected) };
                try
                {
                    if (file == rootFile && files.Any(other => other != file && File.ReadAllText(other) == File.ReadAllText(file))) continue;
                    var data = JObject.Parse(File.ReadAllText(file));
                    var date = DateTime.TryParse((string)data["created_utc"], CultureInfo.InvariantCulture,
                        DateTimeStyles.RoundtripKind, out var created) ? created.ToLocalTime() : File.GetLastWriteTime(file);
                    entry.Title = date.ToString("yyyy/MM/dd  HH:mm:ss.fff");
                    var count = (int?)data["sample_count"];
                    var rms = (float?)data["position_rms_m"];
                    var size = (float?)data["marker_size_m"];
                    entry.Detail = string.Join("  |  ", new[]
                    {
                        size.HasValue ? $"{size.Value * 1000:F0} mm" : null,
                        (string)data["tracker_serial"], count.HasValue ? $"{count} " + (count == 1 ? "sample" : "samples") : null,
                        rms.HasValue ? $"RMS {rms.Value * 1000:F1} mm" : null
                    }.Where(value => !string.IsNullOrWhiteSpace(value)));
                    if (entry.Detail.Length == 0) entry.Detail = Title + " saved result";
                    if (data["RightUMI"] is JObject right && data["LeftUMI"] is JObject left)
                    {
                        entry.Detail = "XYZ: R " + Vector(right["translation_trim_m_xyz"], 1000f) + " mm  |  L " +
                            Vector(left["translation_trim_m_xyz"], 1000f) + " mm";
                        entry.Description = "Rotation XYZ: Right " + Vector(right["rotation_trim_deg_xyz"]) + " deg  |  Left " +
                            Vector(left["rotation_trim_deg_xyz"]) + " deg";
                    }
                    else if (data["rotation_trim_deg_xyz"] is JArray rotation)
                        entry.Detail = "Rotation: " + Vector(rotation) + " deg";
                    else if (data["T_Marker_Pelvis"] is JObject placement)
                    {
                        entry.Detail = "Offset: " + Vector(placement["position_m"], 1000f) + " mm";
                        var pose = MarkerBoardCalibrationPoseUtility.Read(placement);
                        var angles = pose.rotation.eulerAngles;
                        entry.Description = $"Rotation: {UnityEngine.Mathf.DeltaAngle(0f, angles.x):0.#}, " +
                            $"{UnityEngine.Mathf.DeltaAngle(0f, angles.y):0.#}, {UnityEngine.Mathf.DeltaAngle(0f, angles.z):0.#} deg";
                    }
                    else if (data["T_SteamVrUnity_Marker"] is JObject marker)
                        entry.Description = "Marker position: " + Vector(marker["position_m"], 1000f) + " mm";
                    if (data["mount_id"] != null)
                        entry.Description = (entry.Description == null ? "" : entry.Description + "  |  ") +
                            "Board ID: " + ((string)data["mount_id"]).Substring(0, Math.Min(8, ((string)data["mount_id"]).Length));
                    entry.Error = Validate(file);
                }
                catch (Exception error) when (Expected(error))
                { entry.Title = "Unreadable saved file"; entry.Error = "This file is invalid or unavailable. Choose another result."; }
                entries.Add(entry);
            }
            if (!ReadOnly && selected != null && selected != SceneArtifactSelection.Default && !entries.Any(entry => entry.Current))
                entries.Insert(0, new SceneArtifactEntry { Title = "Previous selection unavailable", Current = true,
                    Error = "The selected file is missing or unreadable. Choose another result and load it." });
            return entries;
        }

        private static string Vector(JToken token, float scale = 1f)
        {
            if (!(token is JArray values) || values.Count != 3) throw new FormatException("Invalid vector");
            return string.Join(", ", values.Select(value => ((float)value * scale).ToString("0.#", CultureInfo.InvariantCulture)));
        }

        public string Apply(SceneArtifactEntry entry)
        {
            if (ReadOnly) return "Capture logs are diagnostic records. Start a new capture to calibrate.";
            var path = entry.Path;
            if (path != SceneArtifactSelection.Default)
            {
                var candidate = path ?? SceneArtifactSelection.LatestFiles(Root, FileName, Sessions).FirstOrDefault();
                var error = candidate == null ? MissingResultMessage : Validate(candidate);
                if (error != null) return error;
            }
            SceneArtifactSelection.Select(Root, FileName, path);
            Reload?.Invoke();
            return null;
        }

        public static bool Expected(Exception error) => error is IOException || error is UnauthorizedAccessException ||
            error is JsonException || error is FormatException || error is ArgumentException || error is InvalidCastException || error is OverflowException;
    }

    public static class SceneArtifactCatalog
    {
        public static SceneArtifactGroup Board(string root, Action reload) => new SceneArtifactGroup
        {
            Title = "Board", Root = root, FileName = "markerboard_calibration.json", Sessions = true, Reload = reload, ProducerScene = "MarkerBoard Calibration",
            Hint = "Choose the rigid board transform used by Coordinate Calibration.",
            Validate = path => MarkerBoardCalibrationStore.LoadLatestMount(root, out _, out _, path) ? null :
                "Invalid board calibration. Check the file and calibration quality."
        };

        public static SceneArtifactGroup Captures(string root) => new SceneArtifactGroup
        {
            Title = "Capture logs", Root = root, FileName = "markerboard_calibration_capture.json", Sessions = true, ReadOnly = true, ProducerScene = "MarkerBoard Calibration",
            Hint = "Capture diagnostics only. Samples from a previous Quest session are not restored.",
            Validate = path => JObject.Parse(File.ReadAllText(path))["samples"] is JArray ? null : "Capture samples are missing."
        };

        public static SceneArtifactGroup Registration(string root, Func<MarkerBoardCalibrationRecord> mount, Action reload) => new SceneArtifactGroup
        {
            Title = "Registration", Root = root, FileName = "coordinate_calibration_registration.json", Sessions = true, Reload = reload, ProducerScene = "Coordinate Calibration",
            Hint = "Loading clears live alignment. Confirm the origin and reapply with a fresh marker.",
            Validate = path => mount() == null ? "Choose a valid board calibration first." :
                MarkerBoardCalibrationStore.TryLoadFixedMarker(root, mount(), out _, out _, path) ? null :
                "Different board or invalid registration. Choose a result for the selected board."
        };

        public static SceneArtifactGroup Rotation(string root, Func<MarkerBoardCalibrationRecord> mount, Action reload) => new SceneArtifactGroup
        {
            Title = "Rotation trim", Root = root, FileName = MarkerBoardCalibrationStore.RotationTrimFileName, AllowDefault = true, Reload = reload, ProducerScene = "Coordinate Calibration",
            Hint = "Rotation adjustments must belong to the selected board.",
            Validate = path => MarkerBoardCalibrationStore.TryLoadRotationTrim(root, mount(), out _, path) ? null :
                "Different board or invalid rotation trim. Choose a matching result or use default."
        };

        public static SceneArtifactGroup Trim(string root, Action reload) => new SceneArtifactGroup
        {
            Title = "UMI trim", Root = root, FileName = UmiCalibrationTrimStore.FileName, AllowDefault = true, Reload = reload, ProducerScene = "UMI Calibration Trim",
            Hint = "Shared by UMI Calibration Trim and Data Collection. Both hands load together.",
            Validate = path => UmiCalibrationTrimStore.TryLoad(root, out _, out _, path) ? null : "Invalid UMI trim. Choose another result."
        };

        public static SceneArtifactGroup UmiMarker(string root, string role, Action reload) => new SceneArtifactGroup
        {
            Title = role == UmiMarkerCalibrationStore.RightRole ? "Right UMI" : "Left UMI", Root = root,
            FileName = UmiMarkerCalibrationStore.FileName(role), Reload = reload,
            ProducerScene = "UMI Marker Calibration",
            Hint = "Loads the saved tracker-to-marker transform for this hand.",
            Validate = path => UmiMarkerCalibrationStore.TryLoad(root, role, out _, out _, path) ? null :
                "Invalid hand calibration. Check the tracker role and 80 mm marker size."
        };

        public static SceneArtifactGroup Placement(string root, Action reload) => new SceneArtifactGroup
        {
            Title = "Robot placement", Root = root, FileName = DataCollectionRobotPlacementStore.FileName, AllowDefault = true, Reload = reload, ProducerScene = "Data Collection",
            Hint = "Loads the marker-relative robot placement. Coordinate Calibration must be applied.",
            Validate = path => DataCollectionRobotPlacementStore.TryLoad(root, out _, out _, path) ? null :
                "Invalid robot placement. Choose another result or use default."
        };
    }
}
