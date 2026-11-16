"""Read-only live apparent hand-moment monitor; never sends robot commands."""
import argparse
from collections import deque
import json
import time
from pathlib import Path
import numpy as np
from .wrench_monitor import WrenchMonitor, is_fresh


class WrenchView:
    def __init__(self, port, stale_s):
        import viser
        from viser.extras import ViserUrdf
        from igris_pyroki.solver import load_pyroki_urdf
        from igris_pyroki.joint_map import IgrisJointMap
        from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
        from igris_pyroki.bimanual_object_runtime import rcv_hand_q_with_mcp_flexion
        self.server = viser.ViserServer(host='127.0.0.1', port=port)
        self.stale_s = stale_s
        self.last_sample = None
        self.rendered = 0
        s = self.server
        s.scene.add_grid('/floor', width=3., height=3.)
        self.root = s.scene.add_frame('/measured', position=(0,0,.89064), show_axes=False, visible=False)
        self.robot = viser_urdf_with_rgba(ViserUrdf, s, load_pyroki_urdf(load_meshes=True),
                                        root_node_name='/measured/robot', rgba=(55,150,220,.8))
        self.mapping = IgrisJointMap.from_pyroki_names(self.robot.get_actuated_joint_names())
        self.hand = rcv_hand_q_with_mcp_flexion(40.)
        self.axes=[]; self.arrows=[]
        for side,color in [('left',(180,65,155)),('right',(220,110,30))]:
            self.axes.append(s.scene.add_frame(f'/measured/{side}_tcp',axes_length=.07,axes_radius=.003,visible=False))
            self.arrows.append(s.scene.add_arrows(f'/measured/{side}_moment',
                points=np.zeros((1,2,3),np.float32),colors=color,shaft_radius=.006,
                head_radius=.015,head_length=.03,visible=False))
        s.gui.add_markdown('## 실시간 손끝 환산 토크\n**READ ONLY — 로봇 명령 없음**\n'
            '파랑: 실측 q. 손의 가상 접촉 중심에서 화살표 방향 = 모멘트 회전축(오른손 법칙), 길이 = 크기. '
            '**중력·관성·마찰 미보정 등가 모멘트이며 실제 접촉 토크 / 안전 한계가 아닙니다.**\n'
            'pelvis 기준 FK이며 지면 위치는 표시용입니다. 손가락 MCP 40°는 표시 가정, 실측 아님.')
        self.status=s.gui.add_text('수신 / 계산 상태','STARTING',disabled=True)
        self.latency=s.gui.add_text('수신후 나이 / 계산 / IPC','--',disabled=True)
        self.values=[s.gui.add_text('왼손 |M| / Mxyz (base)','--',disabled=True),s.gui.add_text('오른손 |M| / Mxyz (base)','--',disabled=True)]
        self.quality=s.gui.add_text('조건수 / 잔차 / 표본','--',disabled=True)
        self.scale=s.gui.add_slider('화살표 m / Nm (표시만)',min=.005,max=.08,step=.005,initial_value=.03)
        self.show_axes=s.gui.add_checkbox('가상 손 축 표시',True)
        self.show_arrows=s.gui.add_checkbox('토크 화살표 표시',True)
        s.gui.add_markdown('화살표는 최대 30 cm에서 표시 길이만 제한합니다. 숫자는 제한하지 않습니다. '
            '표본 지연·오류·불안정한 역산은 화살표를 숨깁니다. 기존 제어에 영향을 주는 토크 제한 기능은 없습니다.')
        @s.on_client_connect
        def camera(client):
            client.camera.position=(1.5,1.3,1.65);client.camera.look_at=(.25,0,1.12);client.camera.up_direction=(0,0,1)
        print(f'LIVE WRENCH VISER http://127.0.0.1:{s.get_port()} | READ ONLY',flush=True)

    def update(self,p,now):
        fresh=is_fresh(p,now,self.stale_s)
        self.status.value=p.get('status','UNKNOWN')+('' if fresh else ' | 화살표 미표시')+(' | '+p['error'] if p.get('error') else '')
        if not fresh:
            for arrow,axis in zip(self.arrows,self.axes):
                arrow.visible=False;axis.visible=False
            self.root.visible=False
            self.latency.value='-- stale / unavailable'
            for value in self.values:value.value='-- unavailable (0 Nm가 아님)'
            return
        with self.server.atomic():
            self.root.visible=True
            if self.last_sample!=p['sample_id']:
                self.robot.update_cfg(self.mapping.sdk_to_pyroki(p['q'],hand_q=self.hand))
                self.last_sample=p['sample_id'];self.rendered+=1
            self.latency.value=f"{(now-p['sample_at'])*1000:.1f} ms / {p['compute_ms']:.2f} ms / {(now-p['published_at'])*1000:.1f} ms"
            for side in range(2):
                moment=np.asarray(p['moment'][side]);origin=np.asarray(p['tcp_position'][side]);norm=float(np.linalg.norm(moment))
                valid=bool(p['valid'][side]) and np.isfinite(moment).all()
                end=origin+moment*self.scale.value*min(1.,.3/max(norm*self.scale.value,1e-9))
                arrow=self.arrows[side];axis=self.axes[side]
                arrow.points=np.asarray([[origin,end]],np.float32)
                arrow.visible=bool(self.show_arrows.value and valid and norm>1e-6)
                axis.position=origin;axis.wxyz=p['tcp_wxyz'][side];axis.visible=self.show_axes.value
                self.values[side].value=f'{norm:.2f} Nm | '+', '.join(f'{x:+.2f}' for x in moment)+(' [추정 불량]' if not valid else '')
            self.quality.value=f"κ={np.round(p['condition'],1).tolist()} residual={np.round(100*np.array(p['residual']),1).tolist()}% seq={p['sample_id']}"


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--dds-xml',type=Path)
    sources.add_argument('--replay-npz',type=Path,help='Paced offline input for performance test only')
    parser.add_argument('--namespace',default='igris_c_IG17')
    parser.add_argument('--domain',type=int,default=0)
    parser.add_argument('--port',type=int,default=8131)
    parser.add_argument('--rate-hz',type=float,default=20.)
    parser.add_argument('--stale-s',type=float,default=.25)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--duration',type=float,default=0.,help='Seconds AFTER first estimated sample; 0 unlimited')
    parser.add_argument('--report',type=Path,help='Exclusive new JSON performance report on exit')
    args=parser.parse_args(argv)
    if args.duration<0:parser.error('duration cannot be negative')
    if args.report and args.report.exists():parser.error('report already exists; refusing overwrite')
    monitor=WrenchMonitor(dds_xml=args.dds_xml,domain=args.domain,namespace=args.namespace,
                         replay_npz=args.replay_npz,rate_hz=args.rate_hz,stale_s=args.stale_s)
    view=None;first=None;last=None;timings=deque(maxlen=6000);status_counts={};last_packet={};start=time.monotonic()
    observed=0;last_observed=None
    consumer_cpu=time.process_time();updates=0
    try:
        monitor.start()
        if not args.headless:view=WrenchView(args.port,args.stale_s)
        print('MONITOR STARTED | '+('PACED OFFLINE' if args.replay_npz else 'LIVE LOWSTATE READER ONLY'),flush=True)
        while True:
            tick=time.monotonic();p=monitor.snapshot();last_packet=p
            state=p.get('status');status_counts[state]=status_counts.get(state,0)+1
            if first is None and tick-start>60 and (args.headless or args.duration):
                raise RuntimeError('No first estimate within 60 s; check source/status')
            if p.get('sample_id') is not None and 'compute_ms' in p and p['sample_id']!=last:
                last=p['sample_id'];first=tick if first is None else first
                observed+=1;last_observed=tick
                timings.append([p['sample_id'],tick,p['compute_ms'],(p['published_at']-p['sample_at'])*1000,
                                (tick-p['published_at'])*1000,(tick-p['sample_at'])*1000])
            if view:view.update(p,tick)
            updates+=1
            if state=='ERROR':raise RuntimeError(p.get('error','worker error'))
            if state in ('WORKER_EXITED','REPLAY_FINISHED'):break
            if first is not None and args.duration and tick-first>=args.duration:break
            time.sleep(max(0.,1/30-(time.monotonic()-tick)))
    except KeyboardInterrupt:
        pass
    finally:
        monitor.close()
        if view:view.server.stop()
        elapsed=time.monotonic()-(first if first is not None else start)
        rows=np.asarray(list(timings),float)
        summary=dict(source='paced_recording' if args.replay_npz else 'live_lowstate',requested_compute_hz=args.rate_hz,
            observed_packets=observed,observed_hz=(observed-1)/max(last_observed-first,1e-9) if observed>1 else 0.,elapsed_including_shutdown_s=elapsed,
            retained_timing_rows=len(timings),timing_window='latest up to 6000 packets; counters cover entire session',
            status_counts=status_counts,last_worker_packet=last_packet,rendered_samples=0 if view is None else view.rendered,
            parent_cpu_s=time.process_time()-consumer_cpu,update_iterations=updates,
            note='Timing uses host LowState receipt, not sensor timestamp. Consumer timing excludes browser render/network. No control-loop timing claim.',
            timing_columns=['sample_id','consumer_monotonic_s','compute_ms','receive_to_publish_ms','publish_to_consume_ms','receive_to_consume_ms'])
        if len(rows):
            summary['timings_summary_ms']={name:dict(p50=float(np.median(rows[:,i])),p95=float(np.quantile(rows[:,i],.95)),max=float(rows[:,i].max()))
                for i,name in enumerate(summary['timing_columns']) if i>=2}
            summary['timings']=rows.tolist()
        if args.report:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            with args.report.open('x') as f:json.dump(summary,f,indent=2)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('timings','last_worker_packet')},indent=2),flush=True)


if __name__=='__main__':main()
