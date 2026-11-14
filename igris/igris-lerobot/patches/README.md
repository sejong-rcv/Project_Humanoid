# 선택 사항: 외부 GoPro GUI 패치

IGRIS LeRobot 변경은 `../lerobot/` 소스에 포함되어 있다. 별도의 LeRobot 전체 패치를 적용하지 않는다.

이 디렉터리는 외부 `open-gopro==0.19.8` GUI의 FFmpeg 디코더·종료 처리를 위한 패치만 보관한다.
LeRobot의 GoPro 카메라 드라이버는 이 패치를 요구하지 않는다.

```bash
# gopro-webcam이 설치된 Python 환경에서 실행
python patches/apply_gopro_webcam_patch.py
python patches/test_gopro_webcam.py
gopro-webcam
```

설치기는 SDK 버전과 적용 여부를 확인하고 원본 `util.py`를 백업한다.
