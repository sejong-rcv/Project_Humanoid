#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

namespace
{
std::string g_lastDiagnostic = "UnityOpenCV not called yet.";

// C#에서 넘긴 enum 값을 OpenCV의 predefined ArUco dictionary로 변환한다.
// 현재 프로젝트에서는 4x4_50(0), 6x6_100(1)만 사용한다.
cv::aruco::Dictionary DictionaryFor(int dictionary)
{
    switch (dictionary)
    {
        case 1:
            return cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_100);
        case 0:
        default:
            return cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
    }
}

// solvePnP에 넣을 marker local 3D corner 좌표를 만든다.
// OpenCV image corner 순서에 맞춰 좌상단, 우상단, 우하단, 좌하단 순서이며,
// marker 평면은 z=0, +X는 오른쪽, +Y는 위쪽, +Z는 marker 앞면 normal로 둔다.
std::vector<cv::Point3f> MarkerObjectPoints(float markerSizeMeters)
{
    const float halfSize = markerSizeMeters * 0.5f;
    return {
        {-halfSize, halfSize, 0.0f},
        {halfSize, halfSize, 0.0f},
        {halfSize, -halfSize, 0.0f},
        {-halfSize, -halfSize, 0.0f},
    };
}

// OpenCV pixel 좌표를 그대로 C# float 배열에 복사한다.
// 현재 pose detection 경로에서는 Unity texture 좌표로 되돌려야 하므로 사용하지 않는다.
void CopyPoints2D(const std::vector<cv::Point2f>& points, float* output)
{
    for (int i = 0; i < static_cast<int>(points.size()); i++)
    {
        output[i * 2] = points[i].x;
        output[i * 2 + 1] = points[i].y;
    }
}

// OpenCV top-left/y-down pixel 좌표를 Unity texture buffer row 좌표로 변환해서 복사한다.
// native 내부에서는 row flip된 OpenCV 이미지를 쓰지만, C#은 원래 GetColors() buffer에 그리므로 y를 다시 뒤집는다.
void CopyOpenCvPointsAsUnityTexturePoints(const std::vector<cv::Point2f>& points, int height, float* output)
{
    for (int i = 0; i < static_cast<int>(points.size()); i++)
    {
        output[i * 2] = points[i].x;
        output[i * 2 + 1] = static_cast<float>(height - 1) - points[i].y;
    }
}

// solvePnP가 반환한 OpenCV camera pose를 Unity camera-local pose로 변환해서 복사한다.
// OpenCV camera는 +Y가 image 아래쪽이고 Unity camera는 +Y가 위쪽이므로 F=diag(1,-1,1)을 적용한다.
// t_unity = F * t_opencv, R_unity = F * R_opencv * F 이며 rvec은 (-rx, ry, -rz)가 된다.
void CopyOpenCvPoseAsUnityCameraPose(const cv::Mat& rvec, const cv::Mat& tvec, float* pose)
{
    pose[0] = static_cast<float>(-rvec.at<double>(0, 0));
    pose[1] = static_cast<float>(rvec.at<double>(1, 0));
    pose[2] = static_cast<float>(-rvec.at<double>(2, 0));
    pose[3] = static_cast<float>(tvec.at<double>(0, 0));
    pose[4] = static_cast<float>(-tvec.at<double>(1, 0));
    pose[5] = static_cast<float>(tvec.at<double>(2, 0));
}
}

// 마지막 native 호출의 diagnostic 문자열을 C#으로 복사한다.
// Android log에서 어떤 dictionary, row flip, solvePnP 상태였는지 확인할 때 사용한다.
extern "C" int UnityOpenCV_GetLastDiagnostic(char* buffer, int bufferSize)
{
    if (buffer == nullptr || bufferSize <= 0)
    {
        return -1;
    }

    const int copyLength = std::min(static_cast<int>(g_lastDiagnostic.size()), bufferSize - 1);
    std::memcpy(buffer, g_lastDiagnostic.data(), copyLength);
    buffer[copyLength] = '\0';
    return copyLength;
}

// RGBA Unity texture buffer에서 ArUco marker id와 corner만 검출한다.
// 입력 buffer는 Unity GetColors() row order라고 가정하고, 내부에서 OpenCV top-left/y-down 이미지로 row flip한다.
// 출력 corner는 C#이 원래 Unity buffer 위에 바로 그릴 수 있도록 다시 Unity texture row 좌표로 반환한다.
extern "C" int UnityOpenCV_DetectArucoMarkers(
    unsigned char* rgba,
    int width,
    int height,
    int dictionary,
    int maxMarkers,
    int* markerIds,
    float* markerCorners)
{
    if (rgba == nullptr || width <= 0 || height <= 0 || maxMarkers <= 0 || markerIds == nullptr || markerCorners == nullptr)
    {
        g_lastDiagnostic = "DetectArucoMarkers invalid input.";
        return -1;
    }

    // Unity texture buffer는 OpenCV Mat의 top-left row 해석과 반대라서 먼저 상하 반전한다.
    cv::Mat rgbaImage(height, width, CV_8UC4, rgba);
    cv::Mat openCvImage;
    cv::flip(rgbaImage, openCvImage, 0);
    cv::Mat grayImage;
    cv::cvtColor(openCvImage, grayImage, cv::COLOR_RGBA2GRAY);

    const cv::aruco::ArucoDetector detector(DictionaryFor(dictionary));
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
    detector.detectMarkers(grayImage, corners, ids);

    g_lastDiagnostic = "DetectArucoMarkers raw width=" + std::to_string(width) +
        " height=" + std::to_string(height) +
        " dictionary=" + std::to_string(dictionary) +
        " row_flip=unity_to_opencv count=" + std::to_string(ids.size());

    const int count = std::min(static_cast<int>(ids.size()), maxMarkers);
    for (int markerIndex = 0; markerIndex < count; markerIndex++)
    {
        markerIds[markerIndex] = ids[markerIndex];
        for (int cornerIndex = 0; cornerIndex < 4; cornerIndex++)
        {
            const int outputIndex = markerIndex * 8 + cornerIndex * 2;
            markerCorners[outputIndex] = corners[markerIndex][cornerIndex].x;
            markerCorners[outputIndex + 1] = static_cast<float>(height - 1) - corners[markerIndex][cornerIndex].y;
        }
    }

    return count;
}

// 특정 ArUco marker 하나의 pose와 overlay용 축 좌표를 계산한다.
// 알고리즘은 detectMarkers -> solvePnP(IPPE_SQUARE) -> projectPoints 순서다.
// 2D corner/axis 출력은 Unity texture row 좌표로 반환하고, 3D pose는 Unity camera-local rvec/tvec로 반환한다.
extern "C" int UnityOpenCV_DetectArucoMarkerPose(
    unsigned char* rgba,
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
    float* markerCorners,
    float* axisPoints,
    float* pose)
{
    if (rgba == nullptr || width <= 0 || height <= 0 || markerSizeMeters <= 0.0f ||
        markerCorners == nullptr || axisPoints == nullptr || pose == nullptr)
    {
        g_lastDiagnostic = "DetectArucoMarkerPose invalid input.";
        return -1;
    }

    // solvePnP는 OpenCV image convention(top-left origin, +y down)을 전제로 하므로 입력 이미지를 row flip한다.
    cv::Mat rgbaImage(height, width, CV_8UC4, rgba);
    cv::Mat openCvImage;
    cv::flip(rgbaImage, openCvImage, 0);
    cv::Mat grayImage;
    cv::cvtColor(openCvImage, grayImage, cv::COLOR_RGBA2GRAY);

    const cv::aruco::ArucoDetector detector(DictionaryFor(dictionary));
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
    detector.detectMarkers(grayImage, corners, ids);

    g_lastDiagnostic = "DetectArucoMarkerPose raw width=" + std::to_string(width) +
        " height=" + std::to_string(height) +
        " dictionary=" + std::to_string(dictionary) +
        " target=" + std::to_string(targetMarkerId) +
        " row_flip=unity_to_opencv count=" + std::to_string(ids.size());

    for (int markerIndex = 0; markerIndex < static_cast<int>(ids.size()); markerIndex++)
    {
        if (ids[markerIndex] != targetMarkerId)
        {
            continue;
        }

        // OpenCV pinhole camera matrix. fx/fy/cx/cy는 C#에서 Meta intrinsics와 현재 image resolution으로 계산해 넘긴다.
        const cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
        const cv::Mat distCoeffs = cv::Mat::zeros(5, 1, CV_64F);
        const auto objectPoints = MarkerObjectPoints(markerSizeMeters);
        cv::Mat rvec;
        cv::Mat tvec;

        bool solved = cv::solvePnP(
            objectPoints,
            corners[markerIndex],
            cameraMatrix,
            distCoeffs,
            rvec,
            tvec,
            false,
            cv::SOLVEPNP_IPPE_SQUARE);
        if (!solved)
        {
            solved = cv::solvePnP(objectPoints, corners[markerIndex], cameraMatrix, distCoeffs, rvec, tvec);
        }

        if (!solved)
        {
            g_lastDiagnostic += " pose=solvePnP_failed";
            return 0;
        }

        CopyOpenCvPointsAsUnityTexturePoints(corners[markerIndex], height, markerCorners);

        // marker local 좌표축 원점, +X, +Y, +Z를 이미지에 재투영한다.
        // 이 값은 pose 검증용 overlay라서 raw OpenCV pose와 raw OpenCV camera matrix로 계산한다.
        const float axisLength = axisLengthMeters > 0.0f ? axisLengthMeters : markerSizeMeters * 0.5f;
        const std::vector<cv::Point3f> axisObjectPoints = {
            {0.0f, 0.0f, 0.0f},
            {axisLength, 0.0f, 0.0f},
            {0.0f, axisLength, 0.0f},
            {0.0f, 0.0f, axisLength},
        };
        std::vector<cv::Point2f> projectedAxis;
        cv::projectPoints(axisObjectPoints, rvec, tvec, cameraMatrix, distCoeffs, projectedAxis);
        CopyOpenCvPointsAsUnityTexturePoints(projectedAxis, height, axisPoints);
        CopyOpenCvPoseAsUnityCameraPose(rvec, tvec, pose);

        g_lastDiagnostic += " pose=solvePnP_unity_camera";
        return 1;
    }

    g_lastDiagnostic += " pose=target_not_found";
    return 0;
}
