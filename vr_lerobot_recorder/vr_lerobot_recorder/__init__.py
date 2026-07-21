"""VR → LeRobot v3 데이터 생성기.

VR publisher(head-cam + 양손 pose, ZMQ)를 subscribe 해 LeRobotDataset(v3.0)으로 기록한다.
lerobot 라이브러리는 의존성으로 설치(pip)해서 쓰고, 이 패키지는 VR 수신·변환·기록 코드만 담는다.
"""
