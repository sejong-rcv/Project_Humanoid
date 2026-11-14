using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;

namespace PassthroughCameraSamples
{
    public static class SceneArtifactSelection
    {
        public const string Default = "@default";
        private static readonly Dictionary<string, string> SnapshotPaths = new Dictionary<string, string>();

        public static string Read(string root, string fileName)
        {
            var path = SelectionPath(root, fileName);
            if (!File.Exists(path)) return null;
            var data = JObject.Parse(File.ReadAllText(path));
            if ((int?)data["schema_version"] != 1 || data["file"]?.Type != JTokenType.String)
                throw new FormatException("Invalid saved-file selection");
            var value = (string)data["file"];
            return value == Default ? Default : CheckedPath(root, fileName, value);
        }

        public static IEnumerable<string> Candidates(string root, string fileName, bool sessions,
            string explicitPath = null)
        {
            var selected = explicitPath ?? Read(root, fileName);
            if (selected == Default) return Array.Empty<string>();
            if (selected != null) return new[] { CheckedPath(root, fileName, selected) };
            return LatestFiles(root, fileName, sessions);
        }

        public static IEnumerable<string> LatestFiles(string root, string fileName, bool sessions) =>
            sessions ? Files(root, fileName).OrderByDescending(path => Path.GetFileName(Path.GetDirectoryName(path)), StringComparer.Ordinal) : File.Exists(Path.Combine(root, fileName))
                ? new[] { Path.Combine(root, fileName) } : Array.Empty<string>();

        public static string[] Files(string root, string fileName)
        {
            if (!Directory.Exists(root)) return Array.Empty<string>();
            return Directory.GetDirectories(root).Select(directory => Path.Combine(directory, fileName))
                .Prepend(Path.Combine(root, fileName)).Where(File.Exists)
                .OrderByDescending(File.GetLastWriteTimeUtc).ThenByDescending(path => path, StringComparer.Ordinal)
                .ToArray();
        }

        public static void Select(string root, string fileName, string path)
        {
            if (path == null)
            {
                var selection = SelectionPath(root, fileName);
                if (File.Exists(selection)) File.Delete(selection);
                return;
            }
            if (path != Default)
            {
                path = CheckedPath(root, fileName, path);
                if (!File.Exists(path)) throw new FileNotFoundException("Saved file is missing", path);
                if (Path.GetDirectoryName(path) == Path.GetFullPath(root)) path = Snapshot(root, fileName);
                path = Path.GetRelativePath(root, path);
            }
            Directory.CreateDirectory(root);
            Replace(SelectionPath(root, fileName), new JObject
            {
                ["schema_version"] = 1, ["file"] = path
            }.ToString());
        }

        public static string SaveLatest(string root, string fileName, string json)
        {
            Directory.CreateDirectory(root);
            if (File.Exists(Path.Combine(root, fileName))) Snapshot(root, fileName);
            var path = Path.Combine(root, fileName);
            Replace(path, json);
            Select(root, fileName, Snapshot(root, fileName));
            return path;
        }

        public static void ResetToDefault(string root, string fileName)
        {
            if (File.Exists(Path.Combine(root, fileName))) Snapshot(root, fileName);
            Select(root, fileName, Default);
            var path = Path.Combine(root, fileName);
            if (File.Exists(path)) File.Delete(path);
        }

        public static bool IsExplicit(string root, string fileName)
        {
            return File.Exists(SelectionPath(root, fileName));
        }

        public static bool AllowsDefault(string root, string fileName)
        {
            try { return !IsExplicit(root, fileName) || Read(root, fileName) == Default; }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is FormatException || error is Newtonsoft.Json.JsonException ||
                                          error is InvalidCastException || error is ArgumentException || error is OverflowException)
            { return false; }
        }

        private static string Snapshot(string root, string fileName)
        {
            var source = Path.Combine(root, fileName);
            var key = Path.GetFullPath(source);
            var text = File.ReadAllText(source);
            if (SnapshotPaths.TryGetValue(key, out var recent) && File.Exists(recent))
            {
                if (File.ReadAllText(recent) == text) return recent;
            }
            else
                foreach (var existing in Files(root, fileName))
                    if (existing != source && File.ReadAllText(existing) == text)
                    { SnapshotPaths[key] = existing; return existing; }
            var directory = Path.Combine(root, DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff") +
                "_saved_" + Guid.NewGuid().ToString("N").Substring(0, 8));
            Directory.CreateDirectory(directory);
            var path = Path.Combine(directory, fileName);
            File.Copy(source, path);
            SnapshotPaths[key] = path;
            return path;
        }

        private static string CheckedPath(string root, string fileName, string path)
        {
            var fullRoot = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            var full = Path.GetFullPath(path);
            if (!Path.IsPathRooted(path) && !full.StartsWith(fullRoot, StringComparison.Ordinal))
                full = Path.GetFullPath(Path.Combine(root, path));
            if (!full.StartsWith(fullRoot, StringComparison.Ordinal) || Path.GetFileName(full) != fileName)
                throw new FormatException("Saved file is outside its scene folder");
            return full;
        }

        private static string SelectionPath(string root, string fileName) =>
            Path.Combine(root, Path.GetFileNameWithoutExtension(fileName) + "_selection.json");

        private static void Replace(string path, string text)
        {
            var temporary = path + ".tmp";
            File.WriteAllText(temporary, text);
            if (File.Exists(path)) File.Replace(temporary, path, null);
            else File.Move(temporary, path);
        }
    }
}
