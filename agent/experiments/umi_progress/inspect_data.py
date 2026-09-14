"""Inspect episode boundaries and make labeled RGB contact sheets."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs'
OUT.mkdir(exist_ok=True)
episodes = pd.read_parquet(ROOT/'data/meta/episodes/chunk-000/file-000.parquet')
for _, row in episodes.iterrows():
    sheet = Image.new('RGB', (6*320, 3*264), 'white')
    draw = ImageDraw.Draw(sheet)
    indices = np.linspace(0, int(row['length'])-1, 6).astype(int)
    for cam_i, cam in enumerate(['head_cam', 'left_cam', 'right_cam']):
        key = f'observation.images.{cam}'
        cap = cv2.VideoCapture(str(ROOT/f'data/videos/{key}/chunk-000/file-000.mp4'))
        offset = round(row[f'videos/{key}/from_timestamp'] * 30)
        for col, frame in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, offset + int(frame))
            ok, image = cap.read()
            if not ok:
                raise RuntimeError((cam, offset, frame))
            rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize((320,240))
            sheet.paste(rgb, (col*320, cam_i*264+24))
            draw.text((col*320+5,cam_i*264+5), f'{cam} ep{int(row.episode_index)} t={frame/30:.2f}s', fill='black')
        cap.release()
    sheet.save(OUT/f'episode_{int(row.episode_index):03d}_contact.jpg')
print('Contact sheets written to', OUT)

# Fine review of the first reach, without assuming the episode end is the goal.
cap = cv2.VideoCapture(str(ROOT/'data/videos/observation.images.head_cam/chunk-000/file-000.mp4'))
sheet = Image.new('RGB', (6*320, 4*264), 'white')
draw = ImageDraw.Draw(sheet)
for i in range(24):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i*15)
    ok, im = cap.read()
    if not ok:
        raise RuntimeError(i)
    x,y = (i%6)*320,(i//6)*264
    sheet.paste(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((320,240)),(x,y+24))
    draw.text((x+5,y+5),f'ep0 t={i/2:.1f}s frame={i*15}',fill='black')
cap.release()
sheet.save(OUT/'first_reach_contact.jpg')
