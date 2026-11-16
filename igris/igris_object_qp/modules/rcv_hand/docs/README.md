# 📚 rcv_hand Docs

기능별 상세 문서입니다.

저장소에 포함하는 실행 코드와 테스트는 `src/`, `scripts/`, `deploy/`, `examples/`,
`tests/`에 있습니다. 하드웨어 일회성 probe와 디버깅 산출물은 `.local_tests/`에
두며 `.gitignore`로 저장소에서 제외합니다.

- [설치와 실행](installation.md)
- [Dynamixel bus device](device.md)
- [Semantic controller](controller.md)
- [Hand modes와 기본 자세](controller.md#hand-modes-and-default-pose)
- [Robot-PC agent와 RPC](agent.md)
- [SSH transport와 CLI](remote.md)
- [Hand control web dashboard](web.md)
- [Safety boundary와 recovery](safety.md)
