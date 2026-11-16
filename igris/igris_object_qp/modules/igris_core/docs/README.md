# 📚 igris-core Docs

README는 설치와 최소 실행만 설명합니다. 기능별 상세 예제는 아래 문서를
사용합니다.

- [설치·설정](install.md)
- [Robot 상태·service](robot.md)
- [Motion](motion.md)
- [안전](safety.md)
- [기록·품질 검사](recording.md)
- [Dynamixel Hand](hand.md)
- [Simulation](simulation.md)

모든 경로는 저장소 루트(`igris_core`)를 기준으로 합니다.

> ⚠️ `Robot` context 진입은 관측 lifecycle만 시작합니다. 실제 상태를 바꾸는
> service와 `LowCmd` 송신은 코드에서 명시적으로 호출해야 합니다.
