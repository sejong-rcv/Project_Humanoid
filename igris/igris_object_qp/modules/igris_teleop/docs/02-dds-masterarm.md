# TOW3 DDS 입력

## 입력 계약

`tow3/transport/masterarm.py`의 `MasterArmSubscriber`가 CycloneDDS Python
`DataReader`를 직접 생성합니다.

| 항목 | 값 |
| --- | --- |
| 기본 domain | `0` |
| 기본 namespace | `igris_c_IG18` |
| topic | `<namespace>/rt/masterarmstate` |
| IDL type | `igris_c::msg::dds::MasterArmState` |
| 수신 QoS | BestEffort, Volatile, KeepLast(1024) |
| 출력 | `MasterArmSample(sequence, received_ns, q31, right_a_pressed)` |

`MasterArmState`의 `joint_state`는 31개 유한값이어야 하며, `joy_state.buttons`는
8개의 `0/1` 값이어야 합니다. 오른쪽 A 입력은 `buttons[6]`의 rising edge로
변환됩니다. 중복 또는 역순 sequence는 application mailbox에서 버립니다.

## CycloneDDS XML

기본 설정은 [`tow3/stage1/tow3_cyclonedds.xml`](../tow3/stage1/tow3_cyclonedds.xml)에
있습니다.

- `<NetworkInterface name="..." />`: 로컬 TOW3 연결 인터페이스
- `<Peer Address="..." />`: TOW3 publisher 주소
- `CYCLONEDDS_URI`: 실행 시 `--dds-xml` 경로로 설정됨

다른 장비를 사용할 때는 XML의 인터페이스와 peer 주소를 수정한 파일을 만들고,
그 파일을 `--dds-xml`로 지정합니다. 코드에 네트워크 주소를 하드코딩하지
않습니다.

## 수신기 사용 예제

```python
from pathlib import Path

from tow3.transport.masterarm import MasterArmSubscriber


def on_sample(sample):
    print(sample.sequence, sample.q31.shape, sample.right_a_pressed)


subscriber = MasterArmSubscriber(
    on_sample,
    dds_xml=Path("tow3/stage1/tow3_cyclonedds.xml"),
    domain=0,
    namespace="igris_c_IG18",
)
subscriber.start()
try:
    input("수신 중입니다. Enter로 종료합니다: ")
finally:
    subscriber.close()
```

이 수신기는 DDS writer를 만들지 않으며 `LowCmd`, torque, service를 송신하지
않습니다.
