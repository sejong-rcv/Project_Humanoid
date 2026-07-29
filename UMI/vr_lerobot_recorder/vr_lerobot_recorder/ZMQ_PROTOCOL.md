# VR → lerobot ZMQ Publish 강령

> VR 담당자가 구현하는 **발행(PUB) 측** 규약입니다. 이 문서대로 ZMQ로 쏘면 lerobot
> 레코더(`lerobot-record-vr`)가 받아서 `LeRobotDataset`으로 녹화합니다.
> lerobot 쪽은 **순수 수신·기록**만 하며 VR로 아무것도 되돌려보내지 않습니다.

## 0. 한 줄 요약

매 프레임 **ZMQ multipart 2-part 메시지**를 ZMQ `PUB` 소켓으로 발행한다.
- **Part 0**: JSON (utf-8) — 타임스탬프, 이미지 메타, 양손 TCP pose, head pose
- **Part 1**: Raw pixel bytes (uint8) — 이미지 raw 픽셀 버퍼

## 1. 전송 방식 (Transport)

| 항목 | 값 |
|---|---|
| 소켓 타입 | `ZMQ_PUB` (VR이 publisher) |
| 바인딩 | VR 머신에서 `bind("tcp://*:5557")` |
| 포트 | 기본 `5557` (lerobot의 `--vr.port`와 일치시키면 됨) |
| 메시지 | 프레임당 **2-part multipart** — `send_multipart([json_bytes, raw_bytes])` |
| 권장 소켓 옵션 | `SNDHWM=4`, `LINGER=0` (백프레셔 최소화) |

- lerobot은 `SUB`로 `tcp://<VR_머신_IP>:5557`에 **connect**합니다.
- **`CONFLATE`는 사용하지 않습니다** — ZMQ `CONFLATE`는 multipart 메시지를 지원하지 않습니다.
  대신 낮은 `RCVHWM=4` + 백그라운드 드레인 루프로 혼잡 시 최신 프레임 유지.
- 즉 **버퍼링·재전송 불필요**: 최신 프레임을 꾸준히 쏘면 됩니다. lerobot이 못 따라가면 오래된 프레임은 버려집니다.
- 토픽 필터 없음(lerobot은 `SUBSCRIBE ""`로 전부 구독).

## 2. 메시지 스키마

### Part 0 — JSON (utf-8 bytes)

```json
{
  "seq": 12345,
  "t_capture": 1718000000.123,
  "image": {"h": 480, "w": 640, "c": 4, "order": "RGBA", "flip_v": true},
  "left":  {"pos": [0.12, -0.03, 0.45], "quat": [0.0, 0.0, 0.0, 1.0]},
  "right": {"pos": [0.10,  0.05, 0.42], "quat": [0.0, 0.0, 0.0, 1.0]},
  "head":  {"pos": [0.00,  0.00, 1.65], "quat": [0.0, 0.0, 0.0, 1.0]}
}
```

### Part 1 — Raw pixel bytes

- 길이: `h * w * c` bytes, dtype `uint8`
- 픽셀 순서: row-major(C 순서), row 0이 상단(`flip_v=false`) 또는 하단(`flip_v=true`)

## 3. 필드 규약

| 필드 | 타입 | 필수 | 설명 |
|---|---|---|---|
| `t_capture` | float | 권장 | 이 번들을 캡처한 시각. **UNIX epoch 초(float)**. |
| `seq` | int | 권장 | 메시지마다 **단조 증가**하는 정수. lerobot의 드롭/stale 감지에 사용. |
| `image` | object | **필수** | 이미지 메타. 아래 필드 포함. |
| └ `h`, `w` | int | **필수** | 이미지 높이, 너비 (픽셀). |
| └ `c` | int | **필수** | 채널 수. `3` (RGB/BGR) 또는 `4` (RGBA/BGRA). |
| └ `order` | string | 권장 | 채널 순서. `"RGB"`, `"RGBA"`, `"BGR"`, `"BGRA"` 중 하나. 기본값 `"RGB"`. |
| └ `flip_v` | bool | 권장 | `true` = 픽셀 버퍼가 bottom-up (row 0이 이미지 하단). lerobot이 수직 반전. 기본값 `false`. |
| `left` / `right` | object | **필수** | 각 컨트롤러의 pose. |
| `head` | object | **필수** | VR HMD pose. 로봇별 lift/waist 목표 변환 전의 canonical body target. |
| └ `pos` | float[3] | **필수** | `[x, y, z]`, **단위 미터**. |
| └ `quat` | float[4] | **필수** | **`[x, y, z, w]` (scalar-last), 정규화된 단위 쿼터니언**. |

**보내지 않는 것:** gripper. v1에서는 lerobot이 gripper 값을 `0.0`으로 채웁니다.

> `image`, `left`, `right`, `head` 키는 lerobot 디코더가 필수로 읽으므로 **철자·중첩을 정확히** 맞춰주세요.
> `seq`, `t_capture` 는 없어도 되지만 권장합니다.

## 4. 발행 주기 & 동기화

- **발행 주기 ≥ 녹화 fps.** 녹화가 30fps면 **~60Hz** 권장.
- 이미지, 양손 pose, head pose는 **반드시 한 메시지(2-part)**에 묶어 같은 `t_capture`로 보냅니다.
- `t_capture`는 캡처 직후의 실제 시각으로. NTP 동기화된 시계면 신선도 판단이 정확해집니다.

## 5. 좌표계 & 단위 (⚠️ Unity 주의)

lerobot은 받은 pose를 **변환 없이 raw로 저장**합니다. v1에서는 **세션 전체에서 일관되기만 하면** 어떤 좌표계든 동작합니다.

- **단위:** 미터. (Unity는 기본 1 unit = 1 m이라 보통 그대로 OK)
- **원점/축:** 무엇을 기준으로 한 좌표인지 문서화해주세요.
- **핸디드니스:** Unity는 **왼손 좌표계**, lerobot/로보틱스는 보통 **오른손 좌표계**. v1은 로봇이 없으니 그대로 보내도 무방 — 일관성만 유지.
- **쿼터니언:** Unity `Quaternion`은 `(x, y, z, w)` 순서로 그대로.

## 6. 이미지 포맷 (RAW 무압축)

- **인코딩:** JPEG/base64 없음. **Raw uint8 픽셀 버퍼**를 Part 1으로 직접 전송.
  - CPU 병목 없음. JPEG 인코딩 비용을 완전히 제거.
- **채널 수 및 순서:** `image.order` 필드로 명시. BGR/BGRA는 lerobot이 RGB로 변환.
  - `c==4` (RGBA/BGRA): lerobot이 알파 채널을 자동으로 드롭 → (H,W,3) RGB.
  - `c==3` (RGB/BGR): 그대로 사용.
- **Unity `GetRawTextureData()`:**
  Unity의 `Texture2D.GetRawTextureData<byte>()` 는 **RGBA32, bottom-up(row 0 = 이미지 하단)** 순서입니다.
  따라서 `order: "RGBA"`, `flip_v: true` 로 보내세요. lerobot이 알파 드롭 + 수직 반전을 처리합니다.

### 대역폭 참고표

| 해상도 | 채널 | FPS | 대역폭 (MB/s) | 대역폭 (Mbps) |
|---|---|---|---|---|
| 640×480 | RGB (c=3) | 30 | ~28 | ~221 |
| 640×480 | RGB (c=3) | 60 | ~55 | ~442 |
| 640×480 | RGBA (c=4) | 30 | ~37 | ~295 |
| 1280×720 | RGB (c=3) | 30 | ~83 | ~663 |
| 1920×1080 | RGB (c=3) | 30 | ~187 | ~1.5 Gbps |

**권장:** 640×480 RGB(c=3로 VR 측에서 알파 드롭 후 전송) 30fps, 유선 1GbE+.
Wi-Fi는 권장하지 않습니다(지터로 인한 프레임 드롭 발생). 1080p는 10GbE 필요.
RGBA 전송보다 RGB-on-wire(VR 측에서 알파 제거)가 대역폭을 33% 절약합니다.

## 7. 합의 체크리스트 (전달 전 확인)

- [ ] VR이 PUB로 `tcp://*:5557` **bind**, lerobot이 `<VR_IP>:5557`로 connect (포트 확정)
- [ ] 메시지 = 프레임당 **2-part multipart**: Part 0 = JSON (utf-8), Part 1 = raw uint8 pixels
- [ ] `image.h`, `image.w`, `image.c`, `image.order`, `image.flip_v` 정확히 명시
- [ ] Part 1 길이 = `h * w * c` bytes (정확히)
- [ ] `t_capture` = 단일 UNIX epoch 초(float), 이미지+양손+head 동일 시점
- [ ] `seq` 단조 증가(권장)
- [ ] `pos` 미터, `quat` `[x,y,z,w]` 정규화
- [ ] `head` pose 포함 및 양손과 동일한 RobotBase/URDF 기준
- [ ] 좌표계(원점·축·핸디드니스) 문서화
- [ ] 해상도 고정, 매 프레임 동일
- [ ] 발행 주기 ≥ 녹화 fps(권장 2배)
- [ ] 어느 물리 컨트롤러가 `left`/`right`인지 명시(handedness)

## 8. 레퍼런스 구현

### 8a. Python (pyzmq)

```python
import json, time
import numpy as np
import zmq

ctx = zmq.Context()
sock = ctx.socket(zmq.PUB)
sock.setsockopt(zmq.SNDHWM, 4)
sock.setsockopt(zmq.LINGER, 0)
sock.bind("tcp://*:5557")

h, w, c = 480, 640, 3  # RGB, top-down
seq = 0
while True:
    seq += 1
    frame_rgb = get_head_frame_rgb()         # (H, W, 3) uint8, row 0 = 이미지 상단
    lp, lq = get_left_pose()                 # ([x,y,z] meters, [x,y,z,w] normalized)
    rp, rq = get_right_pose()
    hp, hq = get_head_pose()
    meta = {
        "t_capture": time.time(),
        "seq": seq,
        "image": {"h": h, "w": w, "c": c, "order": "RGB", "flip_v": False},
        "left":  {"pos": lp, "quat": lq},
        "right": {"pos": rp, "quat": rq},
        "head":  {"pos": hp, "quat": hq},
    }
    sock.send_multipart([json.dumps(meta).encode("utf-8"), frame_rgb.tobytes()])
    time.sleep(1 / 60)                        # ~60Hz
```

### 8b. Unity / C# (NetMQ) — RGBA32 + flip_v

```csharp
// using NetMQ; using NetMQ.Sockets; using Newtonsoft.Json;
var pub = new PublisherSocket();
pub.Options.SendHighWatermark = 4;
pub.Bind("tcp://*:5557");

// 매 프레임 (별도 스레드 또는 Update에서 ~60Hz):
// tex는 RGBA32 포맷 RenderTexture 또는 Texture2D
// Unity GetRawTextureData: RGBA32, bottom-up (row 0 = 이미지 하단)
byte[] rawBytes = tex.GetRawTextureData();   // h * w * 4 bytes, RGBA32, bottom-up
var meta = new {
    t_capture = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0,
    seq = seq++,
    image = new { h = tex.height, w = tex.width, c = 4, order = "RGBA", flip_v = true },
    left  = new { pos = new[]{ lT.position.x, lT.position.y, lT.position.z },
                  quat = new[]{ lT.rotation.x, lT.rotation.y, lT.rotation.z, lT.rotation.w } },
    right = new { pos = new[]{ rT.position.x, rT.position.y, rT.position.z },
                  quat = new[]{ rT.rotation.x, rT.rotation.y, rT.rotation.z, rT.rotation.w } },
    head = new { pos = new[]{ hT.position.x, hT.position.y, hT.position.z },
                 quat = new[]{ hT.rotation.x, hT.rotation.y, hT.rotation.z, hT.rotation.w } },
};
byte[] jsonBytes = System.Text.Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(meta));
pub.SendMoreFrame(jsonBytes).SendFrame(rawBytes);
// lerobot이 자동으로: 알파 드롭 + 수직 반전 → (H, W, 3) RGB top-down
```

> Unity 좌표는 **왼손계·미터**, `Transform.rotation`은 이미 `(x,y,z,w)`. §5의 핸디드니스 주의 참고.

## 9. lerobot 측 수신·실행

```bash
# 설치: pip install -e vr_lerobot_recorder  (lerobot 은 의존성으로 자동 설치)
lerobot-record-vr \
  --dataset.repo_id=$HF_USER/vr_set \
  --dataset.single_task="작업 설명" \
  --dataset.fps=30 \
  --vr.address=<VR_머신_IP> \
  --vr.port=5557 \
  --display_data=true                  # Rerun에 head cam + pose 실시간 표시
```

색상 순서는 메시지의 `image.order` 필드로 자동 처리됩니다. 별도 플래그 불필요.

- 녹화 한 프레임: `observation.images.head` (RGB), `observation.state`(현재 양손+head pose 23), `action`(다음 tick의 23D pose, 1-프레임 시프트). 손 gripper 열은 v1에서 0.
- 키보드: → 에피소드 종료, ← 재녹화, Esc 정지.

## 10. 빠른 연결 점검

1. VR에서 publisher를 켠다.
2. lerobot 머신에서 `--display_data=true`로 `lerobot-record-vr`를 짧게 돌려, **Rerun에 head cam 영상과 pose 스칼라가 뜨는지** 확인.
3. 색상 테스트: R 채널이 강한 프레임(예: 빨강 솔리드 배경)을 보내 `observation.images.head` 채널 0(R)이 큰지 확인. 뒤바뀌면 `image.order`를 다시 확인.
4. 양손 컨트롤러와 HMD를 움직여 `left_ee.*` / `right_ee.*` / `head.*` state/action 값이 따라 움직이는지 확인.

---

## 부록: 핵심 불변식 요약

- 한 메시지 = 2-part multipart: `[JSON bytes, raw uint8 pixels]`
- JSON: `{ seq?, t_capture?, image{h,w,c,order,flip_v}, left{pos,quat}, right{pos,quat}, head{pos,quat} }`
- `pos` 미터 · `quat` `[x,y,z,w]` 정규화 · raw pixels `h*w*c` bytes
- 발행 ≥ 녹화 fps · 이미지와 양손+head는 같은 메시지(같은 `t_capture`)
- 색상: `image.order` 필드로 명시 (RGB/RGBA/BGR/BGRA); `flip_v=true` = bottom-up
- Unity: `GetRawTextureData()` → RGBA32 + `flip_v=true`; lerobot이 자동 처리
- gripper·좌표 변환·tracking valid 활용은 v1 범위 밖(후속)
- Wi-Fi 비권장; 640×480 RGB 30fps 기준 ~28MB/s, 유선 1GbE+ 필요
