using System.Collections;
using System.Collections.Generic;
using Meta.XR.MRUtilityKit;
using UnityEngine;

namespace PassthroughCameraSamples
{
    // Adds invisible physics colliders that follow the Quest Scene API floor anchors.
    public sealed class QuestSceneFloorCollider : MonoBehaviour
    {
        [SerializeField] private float m_thicknessMeters = 0.02f;

        private readonly List<GameObject> m_floorColliderObjects = new();
        private MRUK m_mruk;
        private bool m_createdMruk;

        private IEnumerator Start()
        {
            m_mruk = FindFirstObjectByType<MRUK>();
            if (m_mruk == null)
            {
                var mrukObject = new GameObject("Quest Scene Floor");
                m_mruk = mrukObject.AddComponent<MRUK>();
                m_mruk.SceneSettings = new MRUK.MRUKSettings
                {
                    DataSource = MRUK.SceneDataSource.Device,
                    LoadSceneOnStartup = false,
                    EnableHighFidelityScene = true
                };
                // Calibration owns TrackingSpace in these scenes.
                m_mruk.EnableWorldLock = false;
                m_createdMruk = true;
            }

            m_mruk.RegisterSceneLoadedCallback(RebuildFloorColliders);
            if (!m_createdMruk || m_mruk.IsInitialized)
            {
                yield break;
            }

#if UNITY_ANDROID && !UNITY_EDITOR
            var permissionDeadline = Time.realtimeSinceStartup + 30f;
            while (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(
                       OVRPermissionsRequester.ScenePermission) &&
                   Time.realtimeSinceStartup < permissionDeadline)
            {
                yield return null;
            }

            if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(
                    OVRPermissionsRequester.ScenePermission))
            {
                Debug.LogWarning(
                    "Quest floor collider unavailable: Scene permission was not granted.");
                yield break;
            }
            var loadTask = m_mruk.LoadSceneFromDevice(
                requestSceneCaptureIfNoDataFound: false,
                sceneModel: MRUK.SceneModel.V2FallbackV1);
            while (!loadTask.IsCompleted)
            {
                yield return null;
            }

            if (loadTask.IsFaulted || loadTask.Result != MRUK.LoadDeviceResult.Success)
            {
                Debug.LogWarning(
                    $"Quest floor collider unavailable: Scene API result={loadTask.Status}. " +
                    "Run Space Setup on the headset, then reopen this scene.");
            }
#else
            Debug.Log("Quest floor collider is available only in an Android headset build.");
#endif
        }

        private void OnDestroy()
        {
            if (m_mruk != null)
            {
                m_mruk.SceneLoadedEvent.RemoveListener(RebuildFloorColliders);
            }

            ClearFloorColliders();
        }

        private void RebuildFloorColliders()
        {
            ClearFloorColliders();
            foreach (var room in m_mruk.Rooms)
            {
                foreach (var floor in room.FloorAnchors)
                {
                    if (floor == null || !floor.PlaneRect.HasValue)
                    {
                        continue;
                    }

                    var bounds = floor.PlaneRect.Value;
                    var floorObject = new GameObject("Quest Floor Collider");
                    floorObject.transform.SetParent(floor.transform, false);

                    var collider = floorObject.AddComponent<BoxCollider>();
                    collider.size = new Vector3(
                        bounds.width,
                        bounds.height,
                        Mathf.Max(0.001f, m_thicknessMeters));
                    collider.center = new Vector3(bounds.center.x, bounds.center.y, 0f);
                    m_floorColliderObjects.Add(floorObject);
                }
            }

            Physics.SyncTransforms();
            Debug.Log($"Quest floor colliders ready: {m_floorColliderObjects.Count}");
        }

        private void ClearFloorColliders()
        {
            foreach (var floorObject in m_floorColliderObjects)
            {
                if (floorObject != null)
                {
                    Destroy(floorObject);
                }
            }

            m_floorColliderObjects.Clear();
        }
    }
}
