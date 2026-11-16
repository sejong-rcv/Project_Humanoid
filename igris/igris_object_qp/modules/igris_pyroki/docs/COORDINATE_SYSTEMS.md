# Coordinate systems

이 문서는 package 내부에서 혼동하기 쉬운 joint order와 frame convention을
정의합니다. 변환을 임의로 추가하지 말고 이 계약을 그대로 사용합니다.

## 관절 순서

### IGRIS-C SDK 31축

RobotConfiguration.q_sdk의 순서는 다음과 같습니다.

~~~text
 0  Waist_Yaw          1  Waist_Roll       2  Waist_Pitch
 3  Hip_Pitch_L        4  Hip_Roll_L       5  Hip_Yaw_L
 6  Knee_Pitch_L       7  Ankle_Pitch_L    8  Ankle_Roll_L
 9  Hip_Pitch_R       10  Hip_Roll_R      11  Hip_Yaw_R
12  Knee_Pitch_R      13  Ankle_Pitch_R   14  Ankle_Roll_R
15  Shoulder_Pitch_L  16  Shoulder_Roll_L 17  Shoulder_Yaw_L
18  Elbow_Pitch_L     19  Wrist_Yaw_L     20  Wrist_Roll_L
21  Wrist_Pitch_L     22  Shoulder_Pitch_R 23 Shoulder_Roll_R
24  Shoulder_Yaw_R    25  Elbow_Pitch_R   26  Wrist_Yaw_R
27  Wrist_Roll_R      28  Wrist_Pitch_R   29  Neck_Yaw
30  Neck_Pitch
~~~

주요 index group:

- waist: 0:3
- left arm: 15:22
- right arm: 22:29
- both arms: 15:29 = 14축
- wrists: [19, 20, 21, 26, 27, 28]
- upper body solver: waist + both arms

slice의 끝값은 Python 기준으로 exclusive입니다.

### PyRoki 내부 순서

PyRoki URDF에는 body joint 31개와 RCV hand joint 8개가 함께 존재할 수
있습니다. IgrisJointMap이 joint name으로 SDK/PyRoki 순서를 매핑합니다.
hand joint는 mapping에서 고정되며 RobotConfiguration과 IK 결과는 항상
SDK 31축으로 돌아옵니다.

## Pose

기본 Pose는 pelvis/base frame에서 표현합니다.

- position: [x, y, z] in m
- quaternion: [w, x, y, z]
- rotation delta: quaternion 곱셈 규칙은 PoseDelta와 rigid helper 구현을 따름

IMU가 world에서 측정한 pelvis orientation이면 palm ground target 생성 시
imu_wxyz로 전달합니다. 센서 mounting 회전과 pelvis reconstruction은
서로 다른 단계이므로 caller가 mount convention을 확인해야 합니다.

## Palm frame

- palm center는 hand-root local +Z 방향으로 0.125 m 떨어진 위치입니다.
- ground alignment에서 left hand-root local -Y, right hand-root local +Y가
  ground normal을 향합니다.
- facing stage에서 palm local +X가 반대편 palm center 방향을 향합니다.
- parallel twist는 두 손의 mirrored local Y축을 기준으로 동기화합니다.

이 규칙은 IGRIS-C RCV hand-root frame에 특화된 것입니다. 다른 로봇이나 raw
TOW3 tracker 좌표에 그대로 적용하지 않습니다.

## Virtual object pose

object-centric 모듈의 pose 배열은 다음 7개 값입니다.

~~~text
[qw, qx, qy, qz, x, y, z]  # wxyz_xyz
~~~

T_A_B는 frame B의 pose를 frame A에서 표현한다는 뜻입니다.

~~~text
T_W_B = T_W_A @ T_A_B
~~~

side_grasp_attachments()의 반환 순서는 [left, right]이며, left contact는
양의 grasp axis, right contact는 음의 grasp axis에 놓입니다. 각 contact의
orientation은 caller가 제공합니다.

## Twist와 단위

object QP와 hand spatial Jacobian의 twist 순서는 다음과 같습니다.

~~~text
[linear_x, linear_y, linear_z, angular_x, angular_y, angular_z]
~~~

- position: m
- linear velocity: m/s
- angle: rad
- angular velocity: rad/s

Frame adjoint나 sensor-to-robot 변환은 object QP core가 추론하지 않습니다.
caller 또는 runtime adapter가 같은 common frame으로 변환한 뒤 Jacobian과
object map을 제공합니다.
