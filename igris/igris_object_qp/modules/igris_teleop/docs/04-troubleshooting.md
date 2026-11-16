# 문제 해결

## `uv sync`가 submodule package를 찾지 못함

```bash
git submodule sync --recursive
git submodule update --init --recursive
uv sync --extra dev
```

`third_party/igris_core`와 `third_party/igris_pyroki`가 비어 있지 않은지
확인합니다.

## `MasterArmState`를 받지 못함

먼저 실행 인자를 확인합니다.

```bash
uv run python tow3/stage1/live_viser.py --help
```

그 다음 다음 항목을 확인합니다.

1. `--namespace`가 publisher namespace와 같은가?
2. `--domain`이 publisher domain과 같은가?
3. `--dds-xml` 파일의 `NetworkInterface`가 실제 인터페이스 이름인가?
4. XML의 `Peer Address`가 TOW3 publisher 주소인가?
5. 해당 인터페이스에 TOW3와 통신 가능한 주소가 설정되어 있는가?
6. TOW3 publisher가 실제로 `rt/masterarmstate`를 송신 중인가?

viewer 로그에서 `received=0`이면 아직 유효한 sample을 받은 것이 아닙니다.
`invalid` 또는 `callback_errors`가 증가하면 로그의 오류 메시지를 함께
확인합니다. 단위 테스트 통과만으로 DDS 연결을 확인할 수 없습니다.

## viewer가 stale 상태가 됨

`TOW3 stream`의 `age`가 `--stale-s`를 초과한 상태입니다. 네트워크와 publisher
상태를 확인한 뒤 필요할 때만 stale 허용 시간을 조정합니다.

```bash
uv run python tow3/stage1/live_viser.py --stale-s 0.5
```

## 브라우저가 열리지 않음

프로세스가 출력한 `http://127.0.0.1:<port>` 주소를 같은 호스트의 브라우저에서
열고, 해당 port를 이미 다른 프로세스가 사용 중이면 `--port`를 변경합니다.
