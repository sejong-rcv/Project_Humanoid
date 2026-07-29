using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

internal sealed class UrdfImporterAndroidPluginSettings : IPreprocessBuildWithReport
{
    private const string UrdfImporterPackageName = "com.unity.robotics.urdf-importer";
    private const string AssimpNativePath = "/Runtime/UnityMeshImporter/Plugins/AssimpNet/Native/";

    public int callbackOrder => -1000;

    [InitializeOnLoadMethod]
    private static void ConfigureOnEditorLoad()
    {
        ConfigureAssimpNativePlugins();
    }

    public void OnPreprocessBuild(BuildReport report)
    {
        ConfigureAssimpNativePlugins();
    }

    private static void ConfigureAssimpNativePlugins()
    {
        PatchAssimpNativePluginMetas();

        foreach (var importer in PluginImporter.GetAllImporters())
        {
            var path = NormalizePath(importer.assetPath);
            if (!IsUrdfImporterAssimpNativePlugin(path))
            {
                continue;
            }

            var changed = false;
            changed |= SetCompatible(importer, BuildTarget.Android, false);
            changed |= SetAnyPlatform(importer, false);

            if (path.Contains("/win/x86/"))
            {
                changed |= SetEditorData(importer, "Windows", "x86");
                changed |= SetCompatible(importer, BuildTarget.StandaloneWindows, true);
                changed |= SetCompatible(importer, BuildTarget.StandaloneWindows64, false);
            }
            else if (path.Contains("/win/x86_64/"))
            {
                changed |= SetEditorData(importer, "Windows", "x86_64");
                changed |= SetCompatible(importer, BuildTarget.StandaloneWindows, false);
                changed |= SetCompatible(importer, BuildTarget.StandaloneWindows64, true);
            }
            else if (path.Contains("/linux/x86_64/"))
            {
                changed |= SetEditorData(importer, "Linux", "x86_64");
                changed |= SetCompatible(importer, BuildTarget.StandaloneLinux64, true);
            }

            if (changed)
            {
                importer.SaveAndReimport();
                Debug.Log($"Configured URDF Importer Assimp native plugin for non-Android build use: {path}");
            }
        }
    }

    private static void PatchAssimpNativePluginMetas()
    {
        var packageCache = Path.GetFullPath(Path.Combine(Application.dataPath, "../Library/PackageCache"));
        if (!Directory.Exists(packageCache))
        {
            return;
        }

        foreach (var metaPath in Directory.GetFiles(packageCache, "*.meta", SearchOption.AllDirectories))
        {
            var path = NormalizePath(metaPath);
            if (!IsUrdfImporterAssimpNativePluginMeta(path))
            {
                continue;
            }

            var text = File.ReadAllText(metaPath);
            var patched = DisableAnyPlatform(text);
            if (patched == text)
            {
                continue;
            }

            File.WriteAllText(metaPath, patched);
            Debug.Log($"Patched URDF Importer Assimp native plugin meta to avoid Android build inclusion: {path}");
        }
    }

    private static bool IsUrdfImporterAssimpNativePluginMeta(string path)
    {
        if (!path.Contains(UrdfImporterPackageName) || !path.Contains(AssimpNativePath))
        {
            return false;
        }

        return path.EndsWith(".dll.meta", StringComparison.OrdinalIgnoreCase) ||
               path.EndsWith(".so.meta", StringComparison.OrdinalIgnoreCase) ||
               path.EndsWith(".dylib.meta", StringComparison.OrdinalIgnoreCase);
    }

    private static string DisableAnyPlatform(string text)
    {
        const string AnyEnabledBlock =
            "  - first:\n" +
            "      Any: \n" +
            "    second:\n" +
            "      enabled: 1\n";
        const string AnyDisabledBlock =
            "  - first:\n" +
            "      Any: \n" +
            "    second:\n" +
            "      enabled: 0\n";

        return text.Replace(AnyEnabledBlock, AnyDisabledBlock);
    }

    private static bool IsUrdfImporterAssimpNativePlugin(string path)
    {
        if (!path.Contains(UrdfImporterPackageName) || !path.Contains(AssimpNativePath))
        {
            return false;
        }

        return path.EndsWith(".dll", StringComparison.OrdinalIgnoreCase) ||
               path.EndsWith(".so", StringComparison.OrdinalIgnoreCase) ||
               path.EndsWith(".dylib", StringComparison.OrdinalIgnoreCase);
    }

    private static bool SetCompatible(PluginImporter importer, BuildTarget target, bool enabled)
    {
        if (importer.GetCompatibleWithPlatform(target) == enabled)
        {
            return false;
        }

        importer.SetCompatibleWithPlatform(target, enabled);
        return true;
    }

    private static bool SetAnyPlatform(PluginImporter importer, bool enabled)
    {
        if (importer.GetCompatibleWithAnyPlatform() == enabled)
        {
            return false;
        }

        importer.SetCompatibleWithAnyPlatform(enabled);
        return true;
    }

    private static bool SetEditorData(PluginImporter importer, string os, string cpu)
    {
        var changed = false;
        if (!importer.GetCompatibleWithEditor())
        {
            importer.SetCompatibleWithEditor(true);
            changed = true;
        }

        if (importer.GetEditorData("OS") != os)
        {
            importer.SetEditorData("OS", os);
            changed = true;
        }

        if (importer.GetEditorData("CPU") != cpu)
        {
            importer.SetEditorData("CPU", cpu);
            changed = true;
        }

        return changed;
    }

    private static string NormalizePath(string path)
    {
        return path.Replace('\\', '/');
    }
}
