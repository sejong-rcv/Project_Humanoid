using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object = UnityEngine.Object;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckArtifactInputRelease()
    {
        var gate = new SceneArtifactInputGate();
        gate.Consume(10, true);
        Require(gate.PollRelease(true, 11) && gate.PollRelease(true, 12) && gate.Blocks(12),
            "Closing the result panel blocks held controller buttons across subsequent frames");
        Require(gate.PollRelease(false, 13) && gate.Blocks(13),
            "The button-release frame is consumed so placement autosave cannot receive a modal release");
        Require(!gate.PollRelease(false, 14) && !gate.Blocks(14),
            "Scene controls resume on the frame after all modal buttons are released");
        gate.Consume(20);
        Require(gate.Blocks(20) && !gate.Blocks(21),
            "Ordinary modal clicks consume only their own frame without latching future inputs");
    }

    private static void CheckArtifactSelection()
    {
        var root = Path.Combine(Output, "selection-" + Guid.NewGuid().ToString("N"));
        try
        {
            var trims = new UmiCalibrationTrimSet();
            trims.Right.TranslationMeters = Vector3.right * 0.01f;
            UmiCalibrationTrimStore.Save(root, trims);
            var first = SceneArtifactSelection.Read(root, UmiCalibrationTrimStore.FileName);
            trims.Right.TranslationMeters = Vector3.right * 0.07f;
            UmiCalibrationTrimStore.Save(root, trims);
            Require(File.Exists(first) && UmiCalibrationTrimStore.TryLoad(root, out var newest, out _) &&
                    Mathf.Abs(newest.Right.TranslationMeters.x - 0.07f) < 1e-6f,
                "Saving a new trim retains the previous version and selects the new values");
            SceneArtifactSelection.Select(root, UmiCalibrationTrimStore.FileName, first);
            Require(UmiCalibrationTrimStore.TryLoad(root, out var older, out _) &&
                    Mathf.Abs(older.Right.TranslationMeters.x - 0.01f) < 1e-6f,
                "An explicitly chosen older trim wins over the latest root file");
            File.Delete(first);
            Require(!UmiCalibrationTrimStore.TryLoad(root, out _, out _) &&
                    !SceneArtifactSelection.AllowsDefault(root, UmiCalibrationTrimStore.FileName),
                "A missing pinned trim fails closed instead of loading newer or default values");
            var menu = SceneArtifactCatalog.Trim(root, null);
            Require(menu.Entries().Any(entry => entry.Current && entry.Error != null),
                "The picker explains a missing selection while still offering other saved results");
            File.WriteAllText(Path.Combine(root, "umi_calibration_trim_selection.json"), "{broken");
            Require(!UmiCalibrationTrimStore.TryLoad(root, out _, out _) &&
                    menu.Entries().Any(entry => entry.Error == null && entry.Path != null),
                "A corrupt selection blocks fallback while the picker keeps valid recovery choices");
            var latest = menu.Entries().Single(entry => entry.Path == null && entry.Error == null);
            Require(menu.Apply(latest) == null && UmiCalibrationTrimStore.TryLoad(root, out var recovered, out _) &&
                    Mathf.Abs(recovered.Right.TranslationMeters.x - 0.07f) < 1e-6f,
                "Loading Latest saved repairs a broken selection and loads the real newest values");
            SceneArtifactSelection.Select(root, UmiCalibrationTrimStore.FileName, SceneArtifactSelection.Default);
            Require(!UmiCalibrationTrimStore.TryLoad(root, out var defaults, out _) &&
                    defaults.Right.TranslationMeters == Vector3.zero && SceneArtifactSelection.AllowsDefault(root, UmiCalibrationTrimStore.FileName),
                "Default selection explicitly restores zero trim without resurrecting history");
            var placement = new Pose(new Vector3(0.2f, 0.7f, -0.4f), Quaternion.Euler(2f, 8f, 4f));
            DataCollectionRobotPlacementStore.Save(root, placement);
            var saved = SceneArtifactSelection.Read(root, DataCollectionRobotPlacementStore.FileName);
            DataCollectionRobotPlacementStore.Delete(root);
            Require(File.Exists(saved) && !DataCollectionRobotPlacementStore.TryLoad(root, out _, out _) &&
                    SceneArtifactSelection.Read(root, DataCollectionRobotPlacementStore.FileName) == SceneArtifactSelection.Default,
                "Reset preserves placement history and stays at default after another store load");
            SceneArtifactSelection.Select(root, DataCollectionRobotPlacementStore.FileName, saved);
            Require(DataCollectionRobotPlacementStore.TryLoad(root, out var restored, out _) && PoseNear(restored, placement),
                "A reset placement can be restored from the retained version");
            var escaped = false;
            try { SceneArtifactSelection.Select(root, UmiCalibrationTrimStore.FileName, "../umi_calibration_trim.json"); }
            catch (FormatException) { escaped = true; }
            Require(escaped, "Saved-file selection cannot escape its owning scene directory");
            CheckSelectedRegistration(root);
        }
        finally { if (Directory.Exists(root)) Directory.Delete(root, true); }
    }

    private static void CheckSelectedRegistration(string root)
    {
        var board = Path.Combine(root, "board");
        var coordinate = Path.Combine(root, "coordinate");
        var result = new MarkerBoardCalibrationResult { MarkerFromWorldAnker = Pose.identity, QuestFromSteamVr = Pose.identity,
            PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f, MaxPositionErrorMeters = 0.002f,
            MaxRotationErrorDegrees = 0.2f, ExcitationRatio = 0.4d };
        var samples = new[] { new MarkerBoardCalibrationPosePair(Pose.identity, Pose.identity, 1, 1, "fixture") };
        var first = MarkerBoardCalibrationStore.SaveMount(board, result, TestSerial, "selection-stream", "standing", samples);
        MarkerBoardCalibrationStore.LoadLatestMount(board, out var mountA, out _);
        var registration = MarkerBoardCalibrationStore.SaveFixedMarker(coordinate, mountA,
            new Pose(Vector3.right, Quaternion.identity), "selection-stream", "standing");
        MarkerBoardCalibrationStore.SaveRotationTrim(coordinate, mountA, Vector3.right * 0.8f);
        MarkerBoardCalibrationStore.SaveMount(board, result, TestSerial, "selection-stream", "standing", samples);
        MarkerBoardCalibrationStore.LoadLatestMount(board, out var mountB, out _);
        Require(!MarkerBoardCalibrationStore.TryLoadFixedMarker(coordinate, mountB, out _, out _) &&
                !MarkerBoardCalibrationStore.TryLoadRotationTrim(coordinate, mountB, out _),
            "A selected registration and rotation trim are rejected for a different board mount");
        SceneArtifactSelection.Select(board, "markerboard_calibration.json", first);
        var alignment = new CoordinateCalibrationAlignment();
        alignment.LoadLatest(board, coordinate);
        Require(alignment.HasMount && alignment.HasFixedMarker && !alignment.IsApplied && alignment.HasRotationTrim &&
                Mathf.Abs(alignment.RotationAdjustmentDegrees.x - 0.8f) < 1e-6f,
            "Restoring the matching board restores its registration and trim without applying a stale Quest alignment");
        File.Delete(registration);
        alignment.LoadLatest(board, coordinate);
        Require(!alignment.HasFixedMarker && !alignment.IsApplied,
            "A missing selected registration never silently switches to a different registration");
    }

    private static void CheckArtifactBrowserUi()
    {
        var root = Path.Combine(Output, "browser-" + Guid.NewGuid().ToString("N"));
        try
        {
            var paths = new[] { CalibrationScene, AlignmentScene, UmiCalibrationTrimScene, UmiEeCalibrationScene, DataCollectionScene };
            for (var index = 0; index < paths.Length; index++) CheckSceneArtifactBrowser(paths[index], root, index);
        }
        finally { if (Directory.Exists(root)) Directory.Delete(root, true); }
    }

    private static void CheckSceneArtifactBrowser(string path, string root, int sceneIndex)
    {
        var scene = EditorSceneManager.OpenPreviewScene(path);
        HmdViveCalibrationView view = null;
        SceneArtifactBrowser browser = null;
        try
        {
            var head = FindHead(scene);
            var managerType = new[] { typeof(MarkerBoardCalibrationManager), typeof(CoordinateCalibrationManager),
                typeof(UMICalibrationTrimManager), typeof(UMIMarkerCalibrationManager), typeof(DataCollectionManager) }[sceneIndex];
            var manager = scene.GetRootGameObjects().SelectMany(item => item.GetComponentsInChildren(managerType, true)).Single();
            Set(manager, "m_head", head);
            if (sceneIndex == 4) Invoke(manager, "CreateHeadLockedUi");
            else
            {
                var titles = sceneIndex == 2 ? UMICalibrationTrimManager.ButtonTitles :
                    (string[])managerType.GetField("Titles", BindingFlags.Static | BindingFlags.NonPublic).GetValue(null);
                view = new HmdViveCalibrationView(head, titles, "ArtifactSceneFixture", 0.06f, 0.12f, true, sceneIndex == 2);
                view.RequireSelection = true;
                view.SetStatus(Path.GetFileNameWithoutExtension(path).ToUpperInvariant() + "\nSaved-result browser fixture");
                Set(manager, "m_view", view);
                if (sceneIndex == 1) Set(manager, "m_alignment", new CoordinateCalibrationAlignment());
            }
            Invoke(manager, "ConfigureSavedArtifacts");
            browser = sceneIndex == 4 ? Get<SceneArtifactBrowser>(manager, "m_artifacts") : view.Artifacts;
            var groups = Get<List<SceneArtifactGroup>>(browser, "m_groups");
            Require(groups.All(group => group.Root.StartsWith(Application.persistentDataPath, StringComparison.Ordinal)) &&
                    groups.Any(group => group.FileName == (sceneIndex switch
                    {
                        0 => "markerboard_calibration.json", 1 => "coordinate_calibration_registration.json",
                        2 => UmiCalibrationTrimStore.FileName, 3 => UmiMarkerCalibrationStore.FileName(UmiMarkerCalibrationStore.RightRole),
                        _ => DataCollectionRobotPlacementStore.FileName
                    })),
                Path.GetFileNameWithoutExtension(path) + " connects its picker to the owning production stores");
            if (sceneIndex == 2 || sceneIndex == 4)
                Require(groups.Single(group => group.FileName == UmiCalibrationTrimStore.FileName).Root ==
                        Path.Combine(Application.persistentDataPath, UmiCalibrationTrimStore.DirectoryName),
                    "Trim editing and Data Collection share the same persisted trim selection");
            var fixtureRoot = Path.Combine(root, sceneIndex.ToString());
            groups.Clear();
            groups.AddRange(FixtureGroups(fixtureRoot, sceneIndex));
            Capture(scene, head, "artifacts_" + sceneIndex + "_closed");
            browser.Open();
            Require(!(sceneIndex == 4 ? Get<Transform>(manager, "m_headUiRoot").gameObject : Get<GameObject>(view, "m_root")).activeSelf,
                Path.GetFileNameWithoutExtension(path) + " hides the scene HUD while the results panel is open");
            Capture(scene, head, "artifacts_" + sceneIndex + "_empty");
            for (var groupIndex = 0; groupIndex < groups.Count; groupIndex++)
            {
                SeedArtifactFixture(groups[groupIndex], sceneIndex);
                browser.SelectGroup(groupIndex);
                Capture(scene, head, $"artifacts_{sceneIndex}_{groupIndex}_list");
                var entries = Get<List<SceneArtifactEntry>>(browser, "m_entries");
                for (var page = 1; page < (entries.Count - 1) / 4; page++)
                {
                    Invoke(browser, "Page", 1);
                    Require(Get<int>(browser, "m_selected") == -1, "Changing result pages clears an off-page selection before loading");
                    Capture(scene, head, $"artifacts_{sceneIndex}_{groupIndex}_page_{page + 1}");
                }
                var last = entries.FindLastIndex(entry => entry.Path != null && entry.Error == null);
                if (last >= 0) { browser.SelectEntry(last); Capture(scene, head, $"artifacts_{sceneIndex}_{groupIndex}_last_page"); }
                if (!groups[groupIndex].ReadOnly)
                {
                    var error = entries.FindIndex(entry => entry.Error != null);
                    if (error >= 0) { browser.SelectEntry(error); Capture(scene, head, $"artifacts_{sceneIndex}_{groupIndex}_unavailable"); }
                }
            }
            if (sceneIndex == 2 && view != null) CheckArtifactPointerLoad(scene, head, view, browser, groups[0]);
            browser.Close();
            Require(!browser.IsOpen && browser.BlocksSceneInput,
                Path.GetFileNameWithoutExtension(path) + " consumes the close frame so scene shortcuts cannot also fire");
        }
        finally
        {
            if (view != null) view.Dispose(); else browser?.Dispose();
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static SceneArtifactGroup[] FixtureGroups(string root, int index)
    {
        var board = SceneArtifactCatalog.Board(root, null);
        MarkerBoardCalibrationRecord mount = null;
        Func<MarkerBoardCalibrationRecord> currentMount = () =>
        {
            MarkerBoardCalibrationStore.LoadLatestMount(root, out mount, out _);
            return mount;
        };
        return index switch
        {
            0 => new[] { board, SceneArtifactCatalog.Captures(root) },
            1 => new[] { board, SceneArtifactCatalog.Registration(root, currentMount, null), SceneArtifactCatalog.Rotation(root, currentMount, null) },
            2 => new[] { SceneArtifactCatalog.Trim(root, null) },
            3 => new[] { SceneArtifactCatalog.UmiMarker(root, UmiMarkerCalibrationStore.RightRole, null),
                SceneArtifactCatalog.UmiMarker(root, UmiMarkerCalibrationStore.LeftRole, null) },
            _ => new[] { SceneArtifactCatalog.Trim(root, null), SceneArtifactCatalog.Placement(root, null) }
        };
    }

    private static void SeedArtifactFixture(SceneArtifactGroup group, int sceneIndex)
    {
        var result = new MarkerBoardCalibrationResult { MarkerFromWorldAnker = Pose.identity, QuestFromSteamVr = Pose.identity,
            PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f, MaxPositionErrorMeters = 0.002f,
            MaxRotationErrorDegrees = 0.2f, ExcitationRatio = 0.4d };
        var samples = new[] { new MarkerBoardCalibrationPosePair(Pose.identity, Pose.identity, 1, 1, "fixture") };
        for (var index = 0; index < 6; index++)
        {
            if (group.FileName == "markerboard_calibration.json")
                MarkerBoardCalibrationStore.SaveMount(group.Root, result, TestSerial, "picker-stream", "standing", samples);
            else if (group.ReadOnly) MarkerBoardCalibrationStore.SaveCapture(group.Root, TestSerial, "picker-stream", "standing", samples, "fixture");
            else if (group.FileName == "coordinate_calibration_registration.json" || group.FileName == MarkerBoardCalibrationStore.RotationTrimFileName)
            {
                MarkerBoardCalibrationStore.LoadLatestMount(group.Root, out var mount, out _);
                if (group.FileName == MarkerBoardCalibrationStore.RotationTrimFileName)
                    MarkerBoardCalibrationStore.SaveRotationTrim(group.Root, mount, Vector3.right * index * 0.1f);
                else MarkerBoardCalibrationStore.SaveFixedMarker(group.Root, mount, new Pose(Vector3.right * index, Quaternion.identity), "picker-stream", "standing");
            }
            else if (group.FileName == UmiCalibrationTrimStore.FileName)
                UmiCalibrationTrimStore.Save(group.Root, new UmiCalibrationTrimSet { Right = new UmiCalibrationTrimTransform { TranslationMeters = Vector3.right * index * 0.001f } });
            else if (group.FileName == DataCollectionRobotPlacementStore.FileName)
                DataCollectionRobotPlacementStore.Save(group.Root, new Pose(Vector3.right * index * 0.001f, Quaternion.identity));
            else UmiMarkerCalibrationStore.Save(group.Root, group.Title == "Right UMI" ? UmiMarkerCalibrationStore.RightRole : UmiMarkerCalibrationStore.LeftRole,
                TestSerial, "picker-stream", "standing", result, samples);
        }
        var broken = Path.Combine(group.Root, "20990101_000000_000_invalid");
        Directory.CreateDirectory(broken);
        File.WriteAllText(Path.Combine(broken, group.FileName), "{invalid");
        if (sceneIndex == 1 && group.FileName != "markerboard_calibration.json")
        {
            var mismatched = Path.Combine(group.Root, "20980101_000000_000_other_board");
            Directory.CreateDirectory(mismatched);
            var valid = JObject.Parse(File.ReadAllText(SceneArtifactSelection.Read(group.Root, group.FileName)));
            valid["mount_id"] = "different-board";
            File.WriteAllText(Path.Combine(mismatched, group.FileName), valid.ToString());
        }
    }

    private static void CheckArtifactPointerLoad(UnityEngine.SceneManagement.Scene scene, Transform head,
        HmdViveCalibrationView view, SceneArtifactBrowser browser, SceneArtifactGroup group)
    {
        var applied = 0;
        var loadedX = -1f;
        group.Reload = () => { UmiCalibrationTrimStore.TryLoad(group.Root, out var loaded, out _); loadedX = loaded.Right.TranslationMeters.x; applied++; };
        group.Notice = () => "Unsaved preview edits will be replaced when you load a result.";
        browser.SelectGroup(0);
        var entries = Get<List<SceneArtifactEntry>>(browser, "m_entries");
        var target = entries.FindIndex(entry => entry.Path != null && entry.Path != SceneArtifactSelection.Default && entry.Error == null && !entry.Current);
        browser.SelectEntry(target);
        Require(applied == 0, "Browsing a saved trim does not change the active preview");
        Capture(scene, head, "artifacts_trim_unsaved_notice");
        var pointer = new GameObject("ArtifactPointer").transform;
        try
        {
            pointer.position = head.TransformPoint(new Vector3(0.1f, -0.15f, 0.15f));
            var load = Get<object>(browser, "m_load");
            var collider = load.GetType().GetField("Collider").GetValue(load) as Collider;
            pointer.LookAt(collider.transform.position);
            var sceneClicks = 0;
            view.Clicked += _ => sceneClicks++;
            Physics.SyncTransforms();
            view.Poll(pointer, null, true, false, true, false);
            Require(applied == 1 && sceneClicks == 0 && Mathf.Abs(loadedX - 0.004f) < 0.000001f,
                "A pointer click loads the selected older trim exactly once and does not activate a scene action");
            Capture(scene, head, "artifacts_trim_loaded");
        }
        finally { Object.DestroyImmediate(pointer.gameObject); }
    }
}
