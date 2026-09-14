"""Read-only model probe: change only initial anchor, retaining fixed goal.

Writes isolated diagnostic artifacts, never modifies baseline scores/weights.
"""
import json
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from run import ROOT, CAMS, PREPROCESS, Model, read_at, tensor, head


def main():
    torch.set_num_threads(4)
    model = Model().eval()
    ckpt = torch.load(ROOT/'weights/PROGRESSOR_EPIC_KITCHENS_pretrained_weight.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    out = ROOT/'outputs'
    original = pd.read_csv(out/'progress.csv')
    episodes = pd.read_parquet(ROOT/'data/meta/episodes/chunk-000/file-000.parquet')
    ep = episodes[episodes.episode_index == 2].iloc[0]
    records = []
    sheet = Image.new('RGB', (6*224, 3*254), 'white')
    draw = ImageDraw.Draw(sheet)
    with torch.inference_mode():
        for ci, cam in enumerate(CAMS):
            offset = round(ep[f'videos/observation.images.{cam}/from_timestamp']*30)
            indices = [0,180,offset,offset+45,offset+60,offset+90]
            labels = ['ep1 initial','ep1 goal 6s','ep3 0s','ep3 1.5s','ep3 2s','ep3 3s']
            for col,(idx,label) in enumerate(zip(indices, labels)):
                rgb = Image.fromarray(cv2.cvtColor(read_at(cam,idx),cv2.COLOR_BGR2RGB))
                # Exact spatial preprocessing, before tensor normalization.
                crop = PREPROCESS.transforms[1](PREPROCESS.transforms[0](rgb))
                sheet.paste(crop,(col*224,ci*254+30))
                draw.text((col*224+3,ci*254+3),f'{cam} | {label}', fill='black')
            def feat(idx):
                return F.normalize(model.model(tensor(read_at(cam,idx),'cpu')),dim=-1)
            old_init, local_init, goal = feat(0), feat(offset), feat(180)
            for frame in range(0,181,3):
                current = feat(offset+frame)
                baseline, scale, _ = head(model, old_init, current, goal)
                local, _, _ = head(model, local_init, current, goal)
                saved = original[(original.episode==2)&(original.camera==cam)&(original.frame==frame)].iloc[0]
                assert abs(baseline.item()-saved.mu)<1e-4, (cam,frame,baseline.item(),saved.mu)
                records.append({'camera':cam,'t_s':frame/30,'fixed_initial_mu':baseline.item(),
                                'local_initial_mu':local.item(), 'cos_current_goal':(current*goal).sum().item(),
                                'cos_current_local_initial':(current*local_init).sum().item()})
            print(cam,'CPU baseline parity passed',flush=True)
    df=pd.DataFrame(records)
    df.to_csv(out/'right_diagnostic.csv',index=False)
    sheet.save(out/'model_input_crops.jpg')
    summary=[]
    for cam,part in df.groupby('camera',sort=False):
        row={'camera':cam}
        for key in ['fixed_initial_mu','local_initial_mu']:
            peak=part.loc[part[key].idxmax()]
            row[key]={'start':float(part.iloc[0][key]),'peak':float(peak[key]),'peak_t_s':float(peak.t_s),
                      'peak_minus_start':float(peak[key]-part.iloc[0][key])}
        row['goal_cosine_at_0_2_3s']=part[part.t_s.isin([0.,2.,3.])][['t_s','cos_current_goal']].to_dict('records')
        summary.append(row)
    result={'experiment':'Change initial anchor only to episode-local first frame; same fixed episode-0 6s goal, weights and preprocessing',
            'scope':'episode index 2, first 6 seconds, offline diagnostic, not a new stop rule',
            'baseline_parity':'all 183 CPU predictions within 1e-4 of saved GPU means', 'metrics':summary}
    (out/'right_diagnostic.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
