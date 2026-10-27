"""롤테이너 번호를 담은 QR 이미지 생성 (박스에 붙여 목적지 롤테이너를 알려 주는 용도).

내용은 configs/qr.yaml의 content 형식(예: RT1), 오류 보정은 가장 높은 H(약 30% 가려져도 읽힘).

출력: <out>/rolltainer_<id>.png
실행: python make_qr.py --id 1 [--out output]
"""
import argparse
from pathlib import Path

import cv2
from omegaconf import OmegaConf

CONFIG = Path(__file__).resolve().parents[2] / 'configs/qr.yaml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', type=int, required=True)                                # 롤테이너 번호
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'output')  # 저장 폴더
    args = parser.parse_args()
    cfg = OmegaConf.load(CONFIG).qr

    params = cv2.QRCodeEncoder_Params()
    params.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_H
    qr = cv2.QRCodeEncoder_create(params).encode(cfg.content.format(id=args.id))
    # 한 칸 = 1픽셀로 나오므로 칸 경계가 흐려지지 않게 최근접 보간으로 키움
    image = cv2.resize(qr, None, fx=cfg.module_px, fy=cfg.module_px, interpolation=cv2.INTER_NEAREST)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f'rolltainer_{args.id}.png'
    cv2.imwrite(str(path), image)
    print(path)


if __name__ == '__main__':
    main()
