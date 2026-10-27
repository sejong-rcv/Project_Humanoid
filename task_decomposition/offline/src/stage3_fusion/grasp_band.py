"""두 손 사이에 박스가 있는지 보는 기하 계산 (facing_band).

두 손 중심을 잇는 방향을 가로축(u), 그 수직 방향을 세로축(v)으로 놓는다.
두 손이 함께 있는 세로 범위를 21줄로 나눠, 줄마다 왼손 안쪽 끝 -> 오른손 안쪽 끝으로 선을 긋고
그 선이 박스 마스크 위를 70% 이상 지나는지 본다. 유효한 줄이 7개 이상이고 그중 30% 이상이 통과하면
'두 손 사이에 박스가 있음(between)'으로 본다.
"""
import numpy as np

def facing_band(hand_a,hand_b,box):
    empty=dict(between=False,good_fraction=0.,valid_rows=0,lines=[])
    if not hand_a.any() or not hand_b.any() or not box.any(): return empty
    # 손 픽셀 좌표 (x, y)와 손 중심
    pa=np.argwhere(hand_a)[:,::-1]; pb=np.argwhere(hand_b)[:,::-1]
    a=pa.mean(axis=0); b=pb.mean(axis=0)
    # 두 손 중심 사이 거리, 너무 가까우면 판단 안 함
    span=float(np.linalg.norm(b-a))
    if span<5: return empty
    # u: 손 a -> 손 b 방향(가로), v: u에 수직(세로)
    u=(b-a)/span; v=np.array([-u[1],u[0]])
    # 손 픽셀을 (가로 s, 세로 n) 좌표로 바꿈
    sa=(pa-a)@u; na=(pa-a)@v
    sb=(pb-a)@u; nb=(pb-a)@v
    # 두 손이 함께 있는 세로 범위 (각 손 세로 분포의 10~90% 구간이 겹치는 부분)
    lower=max(np.quantile(na,.1),np.quantile(nb,.1))
    upper=min(np.quantile(na,.9),np.quantile(nb,.9))
    if upper-lower<4: return empty
    lines=[]; good=0; valid=0
    # 그 범위를 21줄로 나눠 줄마다 손-손 사이 선을 검사
    for n in np.linspace(lower,upper,21):
        # 이 높이(±2px)에 있는 각 손의 픽셀
        wa=abs(na-n)<=2; wb=abs(nb-n)<=2
        if not wa.any() or not wb.any(): continue
        # 손 a의 안쪽 끝(가로 95%)부터 손 b의 안쪽 끝(가로 5%)까지, 둘 사이가 5px 미만이면 건너뜀
        left=float(np.quantile(sa[wa],.95)); right=float(np.quantile(sb[wb],.05))
        if right-left<5: continue
        # 선분 위 64개 점 (양 끝 5%씩 제외)
        start=a+u*left+v*n; end=a+u*right+v*n
        points=start[None,:]+np.linspace(.05,.95,64)[:,None]*(end-start)[None,:]
        xy=np.rint(points).astype(int)
        # 화면 밖으로 나가는 선은 제외
        inside=(xy[:,0]>=0)&(xy[:,0]<box.shape[1])&(xy[:,1]>=0)&(xy[:,1]<box.shape[0])
        if not inside.all(): continue
        # 점 중 박스 위에 있는 비율, 70% 이상이면 이 줄은 '박스가 손 사이를 채움'
        coverage=float(box[xy[:,1],xy[:,0]].mean())
        row_ok=coverage>=.7
        valid+=1; good+=row_ok
        lines.append(dict(start=start.tolist(),end=end.tolist(),coverage=coverage))
    # 유효한 줄 7개 이상 + 그중 30% 이상이 박스로 채워지면 두 손 사이에 박스가 있음
    fraction=good/max(valid,1)
    return dict(between=bool(valid>=7 and fraction>=.30),good_fraction=fraction,valid_rows=valid,lines=lines)
