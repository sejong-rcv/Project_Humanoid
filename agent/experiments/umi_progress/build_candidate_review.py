"""Package assistant-authored sampled-frame review for separate user audit."""
import collections
import hashlib
import json
import subprocess

import cv2
import numpy as np
import pandas as pd
from candidate_review import ROOT, OUT, unseen_intervals


def main():
    candidates=json.loads((OUT/'candidates.json').read_text())
    authored=json.loads((ROOT/'review_annotations.json').read_text())
    details=json.loads((OUT/'detail_evidence.json').read_text())
    by_detail={d['id']:d for d in details}
    annotations={a['id']:a for a in authored['annotations']}
    assert len(annotations)==len(authored['annotations'])
    assert set(annotations)=={c['id'] for c in candidates['candidates']}
    assert hashlib.sha256((ROOT/'outputs/progress.csv').read_bytes()).hexdigest()==candidates['source_sha256']
    merged=[]
    for candidate in candidates['candidates']:
        note=annotations[candidate['id']]
        item={**candidate,**note,'review_status':'ASSISTANT_PROVISIONAL_REVIEWED',
              'user_verified':False,'training_eligible':False,
              'user_confirmed_anchor_only':note['decision']=='CONFIRMED_REFERENCE'}
        assert all((OUT/item[key]).is_file() for key in ['clip','contact_sheet'])
        if note.get('evidence'):
            assert note['evidence'] in by_detail
        if note.get('boundary_search_interval_s'):
            lo,hi=note['boundary_search_interval_s']
            assert 0<=lo<=note['representative_t_s']<=hi<=candidates['coverage'][item['episode']]['duration_s']
        merged.append(item)
    summary=dict(collections.Counter(c['decision'] for c in merged))
    coverage=[]
    for row in candidates['coverage']:
        ep=row['episode']
        windows=[(c['start_s'],c['end_s']) for c in merged if c['episode']==ep]
        windows.extend((d['start_s'],d['end_s']) for d in details if d['episode']==ep)
        unseen=unseen_intervals(windows,row['duration_s'])
        coverage.append({'video_number':ep+1,'footage_window_union_s':row['duration_s']-sum(b-a for a,b in unseen),
                         'outside_evidence_windows': [{'start_s':a,'end_s':b,'label':'UNREVIEWED'} for a,b in unseen]})
    result={'review':authored,'selection':candidates['selection'],'source_sha256':candidates['source_sha256'],
            'summary':summary,'coverage_including_detail_windows':coverage,
            'coverage_note':'Window coverage is available context footage, NOT full-rate frame review or labeled duration.',
            'candidates':merged}
    (OUT/'assistant_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    audit_template=pd.DataFrame([{'id':c['id'],'video_number':c['video_number'],'clip_start_s':c['start_s'],'clip_end_s':c['end_s'],
                   'assistant_decision':c['decision'],'candidate_boundary_start_s':c.get('boundary_search_interval_s',[None,None])[0],
                   'candidate_boundary_end_s':c.get('boundary_search_interval_s',[None,None])[1],
                   'reason':c['reason_ko'],'user_decision':'','user_time_s':'','user_note':'',
                   'training_eligible':False} for c in merged])
    # Regenerating evidence must not overwrite the user's subsequent audit.
    if not (OUT/'user_review.csv').exists():
        audit_template.to_csv(OUT/'user_review.csv',index=False)

    shortlist=[c for c in merged if c['decision'] in ['CONFIRMED_REFERENCE','PROVISIONAL_READY','UNCERTAIN']]
    concat=[]
    expected_frames=0
    for c in shortlist:
        evidence=by_detail[c['evidence']] if c.get('evidence') else c
        concat.append(f"file '{evidence['clip']}'")
        expected_frames+=evidence['verified_frames']
    (OUT/'shortlist_concat.txt').write_text('\n'.join(concat)+'\n')
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0',
                    '-i',str(OUT/'shortlist_concat.txt'),'-an','-c:v','libx264','-preset','fast',
                    '-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'shortlist.mp4')],check=True)
    cap=cv2.VideoCapture(str(OUT/'shortlist.mp4'))
    count=0
    while cap.read()[0]:count+=1
    cap.release()
    assert count==expected_frames,(count,expected_frames)

    # One contact sheet lets the user compare the six representative moments.
    sheet=np.full((3*392,2*480,3),245,dtype=np.uint8)
    epmeta=pd.read_parquet(ROOT/'data/meta/episodes/chunk-000/file-000.parquet')
    for i,c in enumerate(shortlist):
        row=epmeta[epmeta.episode_index==c['episode']].iloc[0]
        offset=round(row['videos/observation.images.head_cam/from_timestamp']*30)
        cap=cv2.VideoCapture(str(ROOT/'data/videos/observation.images.head_cam/chunk-000/file-000.mp4'))
        cap.set(cv2.CAP_PROP_POS_FRAMES,offset+round(c['representative_t_s']*30))
        ok,im=cap.read(); cap.release(); assert ok
        x,y=(i%2)*480,(i//2)*392
        sheet[y+32:y+392,x:x+480]=cv2.resize(im,(480,360))
        status={'CONFIRMED_REFERENCE':'REFERENCE','PROVISIONAL_READY':'CANDIDATE','UNCERTAIN':'UNCERTAIN'}[c['decision']]
        cv2.putText(sheet,f'{c["id"]} | {c["representative_t_s"]:.1f}s | {status}',(x+6,y+23),cv2.FONT_HERSHEY_SIMPLEX,.53,(20,20,20),1)
    cv2.imwrite(str(OUT/'shortlist_preview.jpg'),sheet)

    lines=['# 접근 종료 후보 검수 — 1차', '',
           '영상 번호는 1부터 시작합니다. 모든 시각은 각 원본 영상의 시작 기준입니다.', '',
           '**기존 승인 기준 1곳 + 새 후보 4곳 + 보류 1곳**을 우선 확인해 주세요. 나머지 12개 후보의 제외·중복 근거도 아래에 남겼습니다.', '',
           f'[6개 구간 요약 영상 — {count/10:.1f}초](<{OUT}/shortlist.mp4>) · [검수 CSV](<{OUT}/user_review.csv>) · [전체 판정 JSON](<{OUT}/assistant_review.json>)', '',
           '새 후보의 시간 범위는 최초 접근 완료 지점을 찾기 위한 **검수 범위**이며, 범위 전체에 부여한 정답 라벨이 아닙니다. 기존 6초 기준 이외의 판정은 사용자 확인 전입니다. 학습과 로봇 제어는 실행하지 않았습니다.', '',
           '## 우선 검수할 6곳', '', f'![후보 대표 장면](<{OUT}/shortlist_preview.jpg>)', '']
    for c in shortlist:
        lo,hi=c['boundary_search_interval_s']
        name=c.get('evidence',c['id'])
        label={'CONFIRMED_REFERENCE':'기존 승인 기준','PROVISIONAL_READY':'새 접근 완료 후보','UNCERTAIN':'판정 보류'}[c['decision']]
        lines.extend([f'### {c["id"]} — {c["video_number"]}번째 영상 {lo:.1f}~{hi:.1f}초 / {label}', '',
                      c['reason_ko'],'',c.get('limitation_ko',''),'',
                      f'[확대 맥락 영상](<{OUT}/{name}.mp4>) · [3개 카메라 프레임열](<{OUT}/{name}.jpg>)',''])
    lines.extend(['## 전체 영상 검수', '',
                  '후보에 없는 구간은 미완료로 처리하지 않았습니다. 전체 영상을 보며 누락된 접근 완료 시각을 추가해 주세요. 아래 미확인 구간 목록은 JSON에도 있습니다.', ''])
    for row in candidates['coverage']:
        n=row['video_number']
        path=ROOT/f'outputs/episode_{n-1:03d}_progress_h264.mp4'
        assert path.is_file()
        outside=coverage[n-1]['outside_evidence_windows']
        text=', '.join(f'{v["start_s"]:.1f}~{v["end_s"]:.1f}초' for v in outside)
        lines.extend([f'- [{n}번째 전체 영상](<{path}>): {row["duration_s"]:.1f}초. 후보·확대 영상 바깥: {text}.'])
    lines.extend(['','검수 답변 예: `V03-C05: 15.0초 승인`, `V01-C03: 37.4초로 수정`, `누락: 1번째 영상 XX.X초`. CSV의 user_decision / user_time_s / user_note 열을 채워도 됩니다. 판정 범위와 정답 여부는 별도로 관리합니다.', '',
                  '## 나머지 후보와 판단 근거',''])
    for c in merged:
        if c in shortlist:continue
        lines.extend([f'### {c["id"]} — {c["start_s"]:.1f}~{c["end_s"]:.1f}초 / {c["decision"]}', '',
                      c['reason_ko'],'',f'[맥락 영상](<{OUT}/{c["clip"]}>) · [프레임열](<{OUT}/{c["contact_sheet"]}>)',''])
    lines.extend(['## 추출·검토 방법과 한계','',
                  '- 기존 progress.csv를 수정하지 않았습니다. 첫 번째 영상의 시작·목표 reference를 사용하는 원본 점수이며, 시작 기준 변경 실험의 점수는 섞지 않았습니다.',
                  '- 카메라별 전체 점수 상위 25%에 드는 국소 최고점을 선정했습니다. 5샘플 중앙값 평활화, 최고점 최소 간격 2초, prominence 0.06, 카메라 간 2초 이내 최고점 묶음입니다. 이 값들은 후보 탐색 설정이지 종료 임계값이 아닙니다.',
                  '- 후보 18개: 기존 승인 기준 1, 새 후보 4, 보류 1, 같은 접근의 중복·맥락 3, 다른 조작 단계 9입니다.',
                  '- 원래 후보 맥락의 합집합 66.4초 / 전체 120.3초. 확대 요청까지 합치면 69.2초입니다. **영상을 전부 본 시간이나 정답 라벨의 길이가 아닙니다.**',
                  '- 각 후보의 3개 카메라 × 5시점 프레임열을 검토했고, 5개 후보는 각각 6시점을 추가 확인했습니다. 정확한 샘플 시각은 candidates.json과 detail_evidence.json에 있습니다. 두 번째 영상의 확대 구간은 0.2초 간격, 첫 번째 영상 재접근은 1초 간격입니다.',
                  '- 접촉·거리·정지 지연은 측정하지 않았습니다. 이후 들어 올리는 동작은 단계 구분의 맥락일 뿐, 미래 동작의 성공을 접근 완료의 정답 조건으로 사용하지 않았습니다.',
                  '- OTHER_PHASE와 SAME_ATTEMPT_CONTEXT는 후보 사건의 분류입니다. 클립 전체를 음성 라벨로 바꾸지 않았고, 미확인 프레임도 자동 음성으로 만들지 않았습니다.',
                  '- 검수자는 후보에 없는 장면도 확인해 누락을 보완합니다. 이 결과만으로 후보 탐색의 재현율이나 종료 정확도를 계산할 수 없습니다.',''])
    (OUT/'REVIEW.md').write_text('\n'.join(lines))
    print(json.dumps({'counts':summary,'shortlist_frames':count,'shortlist_duration_s':count/10,
                      'footage_window_union_s':sum(r['footage_window_union_s'] for r in coverage),
                      'score_hash_unchanged':True,'report':str(OUT/'REVIEW.md')},indent=2))


if __name__=='__main__':
    main()
