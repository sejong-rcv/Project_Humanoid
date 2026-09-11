"""Make episode-local CFR 30 Hz three-camera videos for frame-index review."""
import json
import subprocess
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/candidate_review_v1/web_media'
CAMS=['head_cam','left_cam','right_cam']


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=pd.read_parquet(ROOT/'data/meta/episodes/chunk-000/file-000.parquet')
    videos=[]
    for _,row in rows.iterrows():
        number=int(row.episode_index)+1
        count=int(row.length)
        path=OUT/f'video-{number}.mp4'
        command=['ffmpeg','-hide_banner','-loglevel','error','-y']
        filters=[]
        for i,cam in enumerate(CAMS):
            command+=['-i',str(ROOT/f'data/videos/observation.images.{cam}/chunk-000/file-000.mp4')]
            offset=round(row[f'videos/observation.images.{cam}/from_timestamp']*30)
            filters.append(f'[{i}:v]trim=start_frame={offset}:end_frame={offset+count},setpts=PTS-STARTPTS,scale=480:360[v{i}]')
        filters.append('[v0][v1][v2]hstack=inputs=3[out]')
        if not path.exists():
            subprocess.run(command+['-filter_complex',';'.join(filters),'-map','[out]','-an','-r','30',
                                    '-frames:v',str(count),'-c:v','libx264','-preset','fast','-crf','20',
                                    '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],check=True)
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
                        'stream=nb_read_frames,r_frame_rate,width,height','-of','json',str(path)]))['streams'][0]
        assert int(info['nb_read_frames'])==count and info['r_frame_rate']=='30/1',info
        videos.append({'number':number,'episode':number-1,'frames':count,'fps':30,
                       'last_time_s':(count-1)/30,'duration_s':count/30,
                       'url':f'/media/video-{number}.mp4','width':1440,'height':360})
        print(f'Video {number}: verified {count} frames / 30 fps',flush=True)
    (OUT/'videos.json').write_text(json.dumps(videos,indent=2))


if __name__=='__main__':main()
