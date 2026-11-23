using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using PassthroughCameraSamples.HmdViveCalibration;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static partial class MarkerBoardCalibrationChecks
{
    internal const string Output = "Temp/MarkerBoardCalibrationChecks";
    internal const string CalibrationScene = "Assets/PassthroughCameraApiSamples/MarkerBoardCalibration/MarkerBoard Calibration.unity";
    internal const string AlignmentScene = "Assets/PassthroughCameraApiSamples/CoordinateCalibration/Coordinate Calibration.unity";
    internal const string UmiEeCalibrationScene =
        "Assets/PassthroughCameraApiSamples/UMIMarkerCalibration/UMI Marker Calibration.unity";
    internal const string UmiCalibrationTrimScene =
        "Assets/PassthroughCameraApiSamples/UMICalibrationTrim/UMI Calibration Trim.unity";
    internal const string DataCollectionScene =
        "Assets/PassthroughCameraApiSamples/DataCollection/Data Collection.unity";
    internal const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
    internal static readonly StringBuilder Report = new StringBuilder();
    private static int s_failures;

    [InitializeOnLoadMethod]
    private static void RunRequestedChecks()
    {
        if (File.Exists(Output + "/build.request"))
            EditorApplication.delayCall += () => Run(true);
        else if (File.Exists(Output + "/run.request"))
            EditorApplication.delayCall += () => Run(false);
    }

    [MenuItem("Tools/MarkerBoard Calibration/Verify scenes and behavior")]
    public static void Verify() => Run(false);

    [MenuItem("Tools/MarkerBoard Calibration/Build Android APK")]
    public static void VerifyAndBuild() => Run(true);

    private static void Run(bool build)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            Debug.LogError("Stop Play Mode before tracker-marker checks.");
            return;
        }

        Directory.CreateDirectory(Output);
        File.Delete(Output + "/run.request");
        File.Delete(Output + "/build.request");
        foreach (var path in Directory.GetFiles(Output, "*.png")) File.Delete(path);
        Report.Clear();
        s_failures = 0;
        Report.AppendLine(DateTime.UtcNow.ToString("O") + " Unity " + Application.unityVersion);
        Report.AppendLine("SYNTHETIC: numerical/state fixtures do not establish physical calibration accuracy.");

        Section("compilation and generated scenes", CheckCompilationAndScenes);
        Section("existing HMD solver and default-view baselines", CheckExistingBaselines);
        Section("robust marker solver", MarkerBoardCalibrationRobustSolverChecks.Verify);
        Section("tracker-marker session and solver", CheckCalibrationSession);
        Section("camera observation contract", CheckCameraContract);
        Section("hand tracking pinch input", CheckHandInputContract);
        Section("StartScene hand selection", CheckStartSceneHandSelection);
        Section("separate X/K persistence", CheckPersistence);
        Section("legacy artifacts and separate canonical roots", CheckSceneArtifactMigration);
        Section("migration retry and canonical precedence", CheckMigrationRetryAndPrecedence);
        Section("saved artifact history and explicit selection", CheckArtifactSelection);
        Section("saved artifact picker in all active scenes", CheckArtifactBrowserUi);
        Section("saved artifact modal buttons wait for release", CheckArtifactInputRelease);
        Section("marker alignment state machine", CheckAlignment);
        Section("alignment synchronous baseline", () => CheckAsyncAlignment(1, 0, false));
        Section("alignment repeated camera results", () => CheckAsyncAlignment(4, 0, false));
        Section("alignment delayed camera results", () => CheckAsyncAlignment(4, 8, false));
        Section("marker reapply delayed camera results", () => CheckAsyncAlignment(4, 8, true));
        Section("alignment safety under repeated polling", CheckAsyncAlignmentSafety);
        Section("HMD marker-relative pelvis placement", CheckHmdMarkerPlacement);
        Section("HMD default grounded pelvis placement", CheckHmdDefaultPlacement);
        Section("Data Collection placement translation steps", DataCollectionPlacementStepChecks.Verify);
        Section("CoordinateCalibration runtime handoff", CheckRuntimeHandoff);
        Section("HMD trajectory ZMQ publisher lifecycle", CheckHmdPosePublisherLifecycle);
        Section("Data Collection EE hold and upper HUD", DataCollectionEeHoldChecks.Verify);
        Section("HMD CoordinateCalibration scene integration", CheckHmdCalibrationHandoff);
        Section("RightUMI and LeftUMI marker constants", CheckUmiMarkerCalibration);
        Section("UMI Calibration Trim UMI pose trim", CheckUmiCalibrationTrim);
        Section("UMIMarkerCalibration copied scene and UI", CheckUmiMarkerCalibrationScene);
        Section("UMI Calibration Trim UMI trim scene and UI", CheckUmiCalibrationTrimScene);
        Section("scene 1 rendered states and input", CheckCalibrationSceneUi);
        Section("scene 2 rendered states and input", CheckAlignmentSceneUi);

        if (s_failures == 0)
        {
            Report.AppendLine("PASS ALL; synthetic Editor verification only. Physical marker/tracker and worn-Quest accuracy remain unverified.");
        }
        else
        {
            Report.AppendLine($"FAIL TOTAL {s_failures}; no build was started.");
        }

        File.WriteAllText(Output + "/results.txt", Report.ToString());
        Debug.Log(Report.ToString());
        if (build && s_failures == 0) BuildApk();
    }

    private static void Section(string name, Action action)
    {
        try
        {
            action();
            Report.AppendLine("PASS SECTION " + name);
        }
        catch (Exception error)
        {
            s_failures++;
            Report.AppendLine("FAIL SECTION " + name + ": " + Unwrap(error));
            Debug.LogException(error);
        }
    }

    private static string Unwrap(Exception error)
    {
        while (error is TargetInvocationException && error.InnerException != null) error = error.InnerException;
        return error.GetType().Name + ": " + error.Message + "\n" + error.StackTrace;
    }

    private static void CheckCompilationAndScenes()
    {
        Require(!EditorUtility.scriptCompilationFailed, "Unity reports no C# compilation failure");
        InvokeScenePreparation();
        Require(File.Exists(CalibrationScene) && File.Exists(AlignmentScene), "Both generated scene assets exist");
        var enabled = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray();
        Require(enabled.Length > 0 && enabled[0].EndsWith("/StartScene.unity", StringComparison.Ordinal),
            "StartScene remains enabled build index 0");
        Require(enabled.Contains(CalibrationScene) && enabled.Contains(AlignmentScene),
            "Both tracker-marker scenes are enabled in build settings");
        Require(enabled.Contains(UmiEeCalibrationScene) && enabled.Contains(UmiCalibrationTrimScene) &&
                enabled.Contains(DataCollectionScene),
            "UMI calibration scenes and Data Collection are enabled in build settings");
        var temporarilyExcluded = new[]
        {
            "Assets/PassthroughCameraApiSamples/UMICalibration/UMICalibration.unity",
            "Assets/PassthroughCameraApiSamples/TableCalibration/TableCalibration.unity",
            "Assets/PassthroughCameraApiSamples/RealTrajectorySend/RealTrajectorySend.unity",
            "Assets/PassthroughCameraApiSamples/RobotPlacement/RobotPlacement.unity",
            "Assets/PassthroughCameraApiSamples/HmdViveCalibration/HmdViveCalibration.unity"
        };
        Require(!enabled.Intersect(temporarilyExcluded).Any(),
            "Temporarily disabled calibration, placement, and legacy trajectory scenes stay out of the build");
        Require(AssetDatabase.AssetPathToGUID(CalibrationScene).Length == 32 &&
            AssetDatabase.AssetPathToGUID(AlignmentScene).Length == 32 &&
            AssetDatabase.AssetPathToGUID(UmiEeCalibrationScene).Length == 32 &&
            AssetDatabase.AssetPathToGUID(UmiCalibrationTrimScene).Length == 32 &&
            AssetDatabase.AssetPathToGUID(DataCollectionScene).Length == 32,
            "All renamed scenes have imported GUIDs");
    }

    private static void InvokeScenePreparation()
    {
        var type = AppDomain.CurrentDomain.GetAssemblies().SelectMany(SafeTypes)
            .FirstOrDefault(t => t.Name == "MarkerBoardCalibrationSceneBuilder");
        var method = type?.GetMethod("PrepareScenes", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
        if (method == null) throw new MissingMethodException("MarkerBoardCalibrationSceneBuilder.PrepareScenes");
        method.Invoke(null, null);
    }

    private static IEnumerable<Type> SafeTypes(Assembly assembly)
    {
        try { return assembly.GetTypes(); }
        catch (ReflectionTypeLoadException error) { return error.Types.Where(t => t != null); }
    }

    private static void CheckExistingBaselines()
    {
        var x = new Pose(new Vector3(0.04f, 0.11f, -0.03f), Quaternion.Euler(11f, -19f, 7f));
        var y = new Pose(new Vector3(1.2f, -0.15f, 2.3f), Quaternion.Euler(4f, 32f, -3f));
        var pairs = Enumerable.Range(0, 16).Select(i =>
        {
            var a = DiversePose(i);
            return new HmdVivePosePair(a, Compose(Compose(Inverse(y), a), x), i);
        }).ToArray();
        Require(HmdViveHandEyeSolver.TrySolve(pairs, out var solved, out var error),
            "Existing HmdVive hand-eye solver baseline: " + error);
        Require(PoseNear(solved.HeadFromTracker, x, 0.0001f, 0.05f) &&
            PoseNear(solved.QuestFromSteamVr, y, 0.0001f, 0.05f), "Existing solver recovers its unchanged known X/Y contract");

        var head = new GameObject("DefaultViewBaselineHead").transform;
        HmdViveCalibrationView view = null;
        try
        {
            view = new HmdViveCalibrationView(head);
            var labels = Get<TextMesh[]>(view, "m_labels");
            var expected = new[] { "X  Next Unassigned", "A  Capture pose", "Y  Solve + save", "B  Reset samples" };
            Require(labels.Select(label => label.text).SequenceEqual(expected),
                "Existing HmdViveCalibrationView default labels remain unchanged");
            Require(!Get<GameObject>(view, "m_root").GetComponentsInChildren<TextMesh>(true)
                    .Any(label => label.name == "HandInputHint"),
                "Existing default view does not gain tracker-marker hand instructions");
        }
        finally
        {
            view?.Dispose();
            Object.DestroyImmediate(head.gameObject);
        }
    }

    private static void BuildApk()
    {
        Directory.CreateDirectory(Output);
        var path = Path.GetFullPath("Temp/DataCollection.apk");
        File.WriteAllText(Output + "/build-progress.txt", "Building " + path + " at " + DateTime.UtcNow.ToString("O"));
        try
        {
            var scenes = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray();
            if (scenes.Length == 0 || !scenes[0].EndsWith("/StartScene.unity", StringComparison.Ordinal) ||
                !scenes.Contains(CalibrationScene) || !scenes.Contains(AlignmentScene))
                throw new InvalidOperationException("Build scene contract changed after verification.");
            var build = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = scenes,
                target = BuildTarget.Android,
                locationPathName = path,
                options = BuildOptions.None
            });
            var text = $"{build.summary.result} errors={build.summary.totalErrors} warnings={build.summary.totalWarnings}\n" +
                $"bytes={build.summary.totalSize} duration={build.summary.totalTime}\n{path}\n" +
                string.Join("\n", build.steps.SelectMany(s => s.messages)
                    .Where(m => m.type == LogType.Error || m.type == LogType.Exception).Select(m => m.content));
            File.WriteAllText(Output + "/build-results.txt", text);
            if (build.summary.result != BuildResult.Succeeded) Debug.LogError(text); else Debug.Log(text);
        }
        catch (Exception error)
        {
            File.WriteAllText(Output + "/build-results.txt", "FAIL " + Unwrap(error));
            Debug.LogException(error);
        }
    }

    internal static void Require(bool success, string description)
    {
        if (!success) throw new InvalidOperationException(description);
        Report.AppendLine("PASS " + description);
    }

    internal static T Get<T>(object target, string field) => (T)target.GetType().GetField(field, Private).GetValue(target);
    internal static void Set(object target, string field, object value) => target.GetType().GetField(field, Private).SetValue(target, value);
    internal static object Invoke(object target, string method, params object[] args) =>
        target.GetType().GetMethod(method, Private).Invoke(target, args);
    internal static Pose Compose(Pose parent, Pose child) => new Pose(parent.position + parent.rotation * child.position,
        parent.rotation * child.rotation);
    internal static Pose Inverse(Pose pose)
    {
        var inverse = Quaternion.Inverse(pose.rotation);
        return new Pose(inverse * -pose.position, inverse);
    }
    internal static bool PoseNear(Pose actual, Pose expected, float metres = 0.0001f, float degrees = 0.1f) =>
        Vector3.Distance(actual.position, expected.position) <= metres && Quaternion.Angle(actual.rotation, expected.rotation) <= degrees;
    internal static Pose DiversePose(int index) => new Pose(
        new Vector3(Mathf.Sin(index * 0.47f) * 0.32f, 1.2f + Mathf.Cos(index * 0.31f) * 0.19f,
            0.8f + Mathf.Cos(index * 0.53f) * 0.27f),
        Quaternion.Euler(Mathf.Sin(index * 0.83f) * 42f, Mathf.Cos(index * 0.61f) * 57f,
            Mathf.Sin(index * 1.17f) * 36f));

    internal static void Capture(Scene scene, Transform head, string name)
    {
        var go = new GameObject("MarkerBoardCalibrationCheckCamera");
        SceneManager.MoveGameObjectToScene(go, scene);
        var camera = go.AddComponent<Camera>();
        camera.scene = scene;
        camera.transform.SetPositionAndRotation(head.position, head.rotation);
        camera.fieldOfView = 70f;
        camera.nearClipPlane = 0.01f;
        camera.farClipPlane = 20f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.12f, 0.15f, 0.18f, 1f);
        camera.stereoTargetEye = StereoTargetEyeMask.None;
        var texture = new RenderTexture(1920, 1080, 24);
        var pixels = new Texture2D(1920, 1080, TextureFormat.RGB24, false);
        var previous = RenderTexture.active;
        try
        {
            camera.targetTexture = texture;
            camera.Render();
            RenderTexture.active = texture;
            pixels.ReadPixels(new Rect(0, 0, 1920, 1080), 0, 0);
            pixels.Apply();
            File.WriteAllBytes(Output + "/" + name + ".png", pixels.EncodeToPNG());
        }
        finally
        {
            RenderTexture.active = previous;
            camera.targetTexture = null;
            texture.Release();
            Object.DestroyImmediate(pixels);
            Object.DestroyImmediate(texture);
            Object.DestroyImmediate(go);
        }
    }

    private static partial void CheckCalibrationSession();
    private static partial void CheckCameraContract();
    private static partial void CheckHandInputContract();
    private static partial void CheckStartSceneHandSelection();
    private static partial void CheckPersistence();
    private static partial void CheckAlignment();
    private static partial void CheckCalibrationSceneUi();
    private static partial void CheckAlignmentSceneUi();
    private static partial void CheckUmiCalibrationTrim();
    private static partial void CheckUmiCalibrationTrimScene();
}
