from piper_sdk import C_PiperInterface

if __name__ == "__main__":
    piper = C_PiperInterface("can_left")
    piper.ConnectPort()
    piper.MotionCtrl_1(0x02,0,0) # 0x02 -> 비상정지 해제 / 리셋 (Resume)
    piper.MotionCtrl_2(0,0,0,0x00) # 0x00 -> 대기 모드 (Standby)

    del piper

    piper = C_PiperInterface("can_right")
    piper.ConnectPort()
    piper.MotionCtrl_1(0x02,0,0) # 0x02 -> 비상정지 해제 / 리셋 (Resume)
    piper.MotionCtrl_2(0,0,0,0x00) # 0x00 -> 대기 모드 (Standby)

    del piper

"""
### MotionCtrl_1(emergency_stop, track_num, grag_teach_ctrl)
|파라미터             |값     |의미                   |
|-----------------|------|---------------------|
|`emergency_stop` |`0x00`|무효 (Invalid)         |
|                 |`0x01`|비상정지 (Emergency Stop)|
|                 |`0x02`|비상정지 해제 / 리셋 (Resume)|
|`track_num`      |`0`   |궤적 번호 (없으면 0)        |
|`grag_teach_ctrl`|`0`   |드래그 티칭 제어 (없으면 0)    |
"""


"""
### MotionCtrl_2(ctrl_mode, move_mode, move_spd_rate_ctrl, mit_mode)
|파라미터                |값      |의미                          |
|--------------------|-------|----------------------------|
|`ctrl_mode`         |`0x00` |대기 모드 (Standby)             |
|                    |`0x01` |CAN 명령 제어 모드                |
|`move_mode`         |`0x00` |MOVE P (Position)           |
|                    |`0x01` |MOVE J (Joint)              |
|                    |`0x02` |MOVE L (Linear)             |
|                    |`0x03` |MOVE C (Circular)           |
|                    |`0x04` |MOVE M (MIT) — 펌웨어 V1.5-2 이후|
|                    |`0x05` |MOVE CPV — 펌웨어 V1.8-1 이후    |
|`move_spd_rate_ctrl`|`0~100`|이동 속도 비율 (%)                |
|`mit_mode`          |`0x00` |위치-속도 모드                    |
|                    |`0xAD` |MIT 모드                      |
|                    |`0xFF` |무효                          |
"""