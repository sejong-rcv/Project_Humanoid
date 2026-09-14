const $ = id => document.getElementById(id);
const player=$('player');
const draftNames={CONFIRMED_REFERENCE:'기존 승인 기준',PROVISIONAL_READY:'접근 완료 후보',UNCERTAIN:'판정 보류',OTHER_PHASE:'운반 · 복귀 등 다른 단계',SAME_ATTEMPT_CONTEXT:'같은 접근의 중복 · 맥락'};
const verdictNames={APPROVE:'승인',ADJUST:'시각 수정',EXCLUDE:'제외',HOLD:'보류'};
let session=null,selected=null,videoInfo=null,currentFrame=0,pendingFrame=null,dirty=false,saving=false;
let datasetId='legacy',jobs=[],registering=false,loadingDataset=false;
const sparkNames={READY:'접근 완료 후보',NOT_YET:'아직 접근 중',OTHER_PHASE:'다른 동작 단계',UNKNOWN:'판단 불가'};
function scoped(path,id=datasetId){return `${path}?dataset=${encodeURIComponent(id)}`;}

function status(message,error=false){$('status').textContent=message;$('status').classList.toggle('error',error);}
async function api(path,options={}){if(options.method==='POST'){const name=$('authorName').value.trim();if(!name||name.length>80||/[\x00-\x1f\x7f]/.test(name)){$('authorName').focus();throw new Error('작성자 이름을 1~80자로 입력해 주세요.');}options={...options,body:JSON.stringify({...JSON.parse(options.body||'{}'),author_name:name})};}if(['/api/session','/api/review'].includes(path))path=scoped(path);const response=await fetch(path,options);const body=await response.json();if(!response.ok)throw new Error(body.error||`요청 실패 (${response.status})`);return body;}
function time(frame=currentFrame){return frame/(videoInfo?.fps||30);}
function allCandidates(){const added=Object.values(session.review.records).filter(r=>!r.source_candidate_id).map(r=>({id:r.id,video_number:r.video_number,decision:'USER_ADDED',representative_t_s:r.time_s??0,start_s:Math.max(0,(r.time_s??0)-2),end_s:(r.time_s??0)+2,reason_ko:'전체 영상 검수 중 사용자가 추가한 후보입니다.'}));return [...session.candidates,...added];}
function labelTime(c){const r=session.review.records[c.id];const t=r?.time_s??c.spark?.suggested_interval_s?.[1]??c.representative_t_s??c.triggers?.[0]?.t_s??c.start_s;return Number(t||0).toFixed(2);}
function visibleCandidates(){return allCandidates().filter(c=>{
  const mode=$('filter').value,r=session.review.records[c.id];
  if(mode==='priority')return ['CONFIRMED_REFERENCE','PROVISIONAL_READY','UNCERTAIN'].includes(c.decision)||c.decision==='USER_ADDED';
  if(mode==='pending')return !r||r.decision==='HOLD';
  if(mode==='added')return c.decision==='USER_ADDED';return true;
});}
function renderList(){
  const list=$('candidateList');list.replaceChildren();let previous=null;
  for(const c of visibleCandidates()){
    if(c.video_number!==previous){const h=document.createElement('div');h.className='group-title';h.textContent=`${c.video_number}번째 영상`;list.append(h);previous=c.video_number;}
    const b=document.createElement('button');b.className='candidate';b.classList.toggle('selected',selected?.id===c.id);b.type='button';
    const title=document.createElement('strong');title.textContent=c.id;
    const meta=document.createElement('div');meta.className='meta';meta.textContent=`${c.video_number}번째 · ${labelTime(c)}초`;
    const tag=document.createElement('span');tag.className='tag';const r=session.review.records[c.id];tag.textContent=r?`저장됨 · ${verdictNames[r.decision]}`:(c.spark?`Spark 초안 · ${sparkNames[c.spark.decision]}`:(draftNames[c.decision]||'내가 추가한 후보'));
    b.append(title,meta,tag);b.addEventListener('click',()=>selectCandidate(c.id));list.append(b);
  }
  if(!list.children.length){const p=document.createElement('p');p.className='muted small';p.textContent='이 목록에 해당하는 후보가 없습니다.';list.append(p);}
  const records=Object.values(session.review.records);$('count').textContent=`저장 ${records.length}건 · 보류 ${records.filter(r=>r.decision==='HOLD').length}건`;
}
function renderMarkers(){const area=$('markers');area.replaceChildren();if(!videoInfo)return;for(const c of allCandidates().filter(c=>c.video_number===videoInfo.number)){
  const marker=document.createElement('button');marker.className='marker';marker.classList.toggle('selected',selected?.id===c.id);marker.style.left=`${Math.min(100,Number(labelTime(c))/videoInfo.last_time_s*100)}%`;marker.title=`${c.id} · ${labelTime(c)}초`;marker.setAttribute('aria-label',marker.title);marker.addEventListener('click',()=>selectCandidate(c.id));area.append(marker);
}}
function allowLeave(){if(saving||loadingDataset){status('저장 또는 데이터셋 불러오기가 끝난 뒤 이동해 주세요.');return false;}return !dirty||window.confirm('저장하지 않은 변경이 있습니다. 이 변경을 버리고 이동할까요?');}
function showFrame(frame){currentFrame=Math.max(0,Math.min(videoInfo.frames-1,frame));$('scrub').value=currentFrame;$('clock').textContent=`${time().toFixed(3)}초 · F${currentFrame}`;}
function seek(frame){if(!videoInfo)return;player.pause();const value=Math.max(0,Math.min(videoInfo.frames-1,Math.round(frame)));showFrame(value);if(player.readyState<1){pendingFrame=value;return;}player.currentTime=value/videoInfo.fps+0.00001;}
function loadVideo(number,frame=0){
  const info=session.videos.find(v=>v.number===number);if(!info)return;
  $('videoSelect').value=String(number);
  if(videoInfo?.number===number){seek(frame);return;}
  player.pause();videoInfo=info;pendingFrame=frame;$('scrub').max=info.frames-1;$('chosenTime').max=info.last_time_s;showFrame(frame);player.src=info.url;player.load();renderMarkers();
}
function renderHistory(){const list=$('historyList');list.replaceChildren();const events=session.review.history.filter(e=>e.record.id===selected?.id).slice().reverse();$('historyCount').textContent=events.length?`(${events.length})`:'';for(const e of events){const li=document.createElement('li');const r=e.record;li.textContent=`${new Date(e.saved_at).toLocaleString('ko-KR')} · ${r.author_name||'작성자 미기록 (기존 이력)'} · ${verdictNames[r.decision]}${r.time_s===null?'':` / ${r.time_s.toFixed(3)}초`}${r.note?` — ${r.note}`:''}`;list.append(li);}}
function renderSelection(){
  const c=selected,r=c?.id?session.review.records[c.id]:null;
  $('selectedTitle').textContent=c?(c.id||'새 누락 후보'):'전체 영상 검수';$('draftDecision').textContent=c?(draftNames[c.decision]||'사용자 추가 후보'):'';
  const w=c?.spark?.suggested_interval_s??c?.boundary_search_interval_s;$('proposedWindow').textContent=w?`추천 검토 구간 ${w[0].toFixed(2)}~${w[1].toFixed(2)}초 · 확정 아님`:c?.spark?'종료 경계 미확정 — 원본 영상에서 선택해 주세요.':'';
  $('reason').textContent=c?.reason_ko||'전체 영상을 보다가 놓친 접근 완료 장면이 있으면 “누락 후보 추가”를 눌러 주세요.';$('limitation').textContent=c?.limitation_ko||'';
  $('verdict').value=r?.decision||(c?.decision==='UNCERTAIN'?'HOLD':['OTHER_PHASE','SAME_ATTEMPT_CONTEXT'].includes(c?.decision)?'EXCLUDE':'APPROVE');
  const suggested=r?r.time_s:(c?.spark?(c.spark.suggested_interval_s?.[1]??null):(c?.representative_t_s??c?.triggers?.[0]?.t_s??c?.start_s));
  $('chosenTime').value=suggested==null?'':Number(suggested).toFixed(3);$('note').value=r?.note||'';
  for(const id of ['save','verdict','chosenTime','captureTime','note','contextStart','proposalTime'])$(id).disabled=!c;
  $('saveInfo').textContent=r?'서버에 저장된 검수입니다. 다시 저장하면 이력이 추가됩니다.':'저장 전에는 확정되지 않습니다.';
  $('sparkPanel').hidden=!c?.spark;
  if(c?.spark){const s=c.spark;$('sparkMeta').textContent=`${sparkNames[s.decision]} · ${s.model} · ${s.wall_s.toFixed(1)}초`;$('sparkReason').textContent=s.reason;$('sparkWarnings').textContent=[s.limitations,...s.warnings].filter(Boolean).join(' / ');$('sparkTimes').replaceChildren();for(const row of s.per_time){const li=document.createElement('li'),b=document.createElement('button');b.type='button';b.textContent=`${row.t_s.toFixed(2)}초 · ${sparkNames[row.state]}`;b.addEventListener('click',()=>seek(row.t_s*videoInfo.fps));li.append(b);const note=document.createElement('span');note.textContent=` ${row.evidence||''}`;li.append(note);$('sparkTimes').append(li);}$('sparkEvidence').href=c.evidence_url;$('sparkRaw').href=s.raw_url;}
  dirty=false;renderHistory();renderList();renderMarkers();
}
function selectCandidate(id){if(!allowLeave())return false;const c=allCandidates().find(x=>x.id===id);if(!c)return false;selected=c;loadVideo(c.video_number,Math.round((c.start_s??0)*30));renderSelection();return true;}
function markDirty(){dirty=true;$('saveInfo').textContent='저장하지 않은 변경이 있습니다.';}
async function reload(){if(!allowLeave())return;const id=datasetId;const next=await api('/api/session');if(id!==datasetId)return;session=next;if(selected?.id)selected=allCandidates().find(c=>c.id===selected.id)||null;renderSelection();status('서버의 최신 초안과 검수 이력을 불러왔습니다.');}

async function switchDataset(id){
  if(!allowLeave()){$('datasetSelect').value=datasetId;return;}
  loadingDataset=true;let next;try{next=await api(scoped('/api/session',id));}finally{loadingDataset=false;}
  datasetId=id;session=next;selected=null;videoInfo=null;dirty=false;player.pause();$('videoSelect').replaceChildren();
  for(const v of session.videos){const option=document.createElement('option');option.value=v.number;option.textContent=`${v.number}번째 · ${v.duration_s.toFixed(1)}초`;$('videoSelect').append(option);}
  $('datasetSelect').value=id;$('exportJson').href=scoped('/api/export');$('exportCsv').href=scoped('/api/export.csv');
  $('filter').value=id==='legacy'?'priority':'pending';
  if(session.candidates.length)selectCandidate(session.candidates[0].id);else{if(session.videos.length)loadVideo(session.videos[0].number);renderSelection();}
  status('선택한 데이터셋의 초안과 검수 이력을 불러왔습니다.');
}

async function refreshJobs(){
  jobs=(await api('/api/jobs')).jobs;
  const select=$('datasetSelect');select.replaceChildren();const legacy=document.createElement('option');legacy.value='legacy';legacy.textContent='기존 검수 · 기록 보존';select.append(legacy);
  const list=$('jobList');list.replaceChildren();
  for(const job of jobs){
    const option=document.createElement('option');option.value=job.id;option.textContent=`${job.repo_id} · ${job.status}`;option.disabled=!job.review_available;select.append(option);
    const line=document.createElement('div');line.className='job-row';const info=document.createElement('span');info.textContent=`${job.repo_id} · ${job.message}${job.total_candidates?` (${job.completed_candidates}/${job.total_candidates})`:''}${job.revision?` · ${job.revision.slice(0,8)}`:''}`;line.append(info);
    if(job.review_available){const open=document.createElement('button');open.type='button';open.textContent='검수 열기';open.addEventListener('click',()=>switchDataset(job.id).catch(e=>status(e.message,true)));line.append(open);}
    if(['FAILED','INTERRUPTED'].includes(job.status)){const retry=document.createElement('button');retry.type='button';retry.textContent='중단 지점부터 재개';retry.addEventListener('click',async()=>{retry.disabled=true;try{await api(`/api/jobs/${job.id}/retry`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});await refreshJobs();}catch(e){status(e.message,true);retry.disabled=false;}});line.append(retry);}
    list.append(line);
  }
  select.value=datasetId;
}
$('datasetSelect').addEventListener('change',e=>switchDataset(e.target.value).catch(error=>{e.target.value=datasetId;status(error.message,true);}));
$('datasetForm').addEventListener('submit',async event=>{event.preventDefault();if(registering)return;registering=true;$('addDataset').disabled=true;try{const result=await api('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:$('datasetUrl').value})});status(`${result.job.repo_id} · ${result.job.message}`);await refreshJobs();}catch(e){status(e.message,true);}finally{registering=false;$('addDataset').disabled=false;}});

$('filter').addEventListener('change',renderList);
$('videoSelect').addEventListener('change',event=>{if(!allowLeave()){event.target.value=videoInfo.number;return;}selected=null;loadVideo(Number(event.target.value),0);renderSelection();});
$('refresh').addEventListener('click',()=>reload().catch(e=>status(e.message,true)));
$('addMissing').addEventListener('click',()=>{if(!videoInfo||!allowLeave())return;player.pause();selected={id:null,video_number:videoInfo.number,decision:'USER_ADDED',representative_t_s:time(),start_s:Math.max(0,time()-2),reason_ko:'전체 영상에서 찾은 새 후보입니다. 시각과 판정을 확인한 뒤 저장해 주세요.'};renderSelection();markDirty();$('chosenTime').focus();});
$('captureTime').addEventListener('click',()=>{player.pause();$('chosenTime').value=time().toFixed(6);markDirty();});
for(const id of ['verdict','chosenTime','note'])$(id).addEventListener('input',markDirty);
$('reviewForm').addEventListener('submit',async event=>{
  event.preventDefault();if(!selected||saving||loadingDataset)return;
  const raw=$('chosenTime').value,frame=raw===''?null:Math.round(Number(raw)*videoInfo.fps);
  if(frame!==null&&(!Number.isFinite(frame)||frame<0||frame>=videoInfo.frames)){status('영상 범위 안의 시각을 입력해 주세요.',true);return;}
  saving=true;$('save').disabled=true;player.pause();
  try{
    const result=await api('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:datasetId,id:selected.id,video_number:selected.video_number,decision:$('verdict').value,frame,note:$('note').value,revision:session.review.revision})});
    session.review=result.review;selected=allCandidates().find(c=>c.id===result.event.record.id);dirty=false;renderSelection();
    status(`${selected.id} · ${verdictNames[result.event.record.decision]} 저장됨${frame===null?'':` / ${(frame/videoInfo.fps).toFixed(3)}초`} · 이력 #${result.event.revision}`);
  }catch(error){status(`${error.message} 입력 내용은 화면에 유지됩니다.`,true);}
  finally{saving=false;$('save').disabled=!selected;}
});
$('scrub').addEventListener('input',event=>seek(Number(event.target.value)));
document.querySelectorAll('[data-step]').forEach(b=>b.addEventListener('click',()=>seek(currentFrame+Number(b.dataset.step))));
async function togglePlayback(){if(!videoInfo)return;if(player.paused){try{await player.play();}catch(e){status(`재생할 수 없습니다: ${e.message}`,true);}}else player.pause();}
$('play').addEventListener('click',togglePlayback);player.addEventListener('play',()=>{$('play').textContent='일시정지';});player.addEventListener('pause',()=>{$('play').textContent='재생';});
player.addEventListener('loadedmetadata',()=>{if(pendingFrame!==null){const f=pendingFrame;pendingFrame=null;seek(f);}player.playbackRate=Number($('speed').value);});
player.addEventListener('seeked',()=>{if(videoInfo)showFrame(Math.round(player.currentTime*videoInfo.fps));});
player.addEventListener('timeupdate',()=>{if(videoInfo&&!player.seeking)showFrame(Math.round(player.currentTime*videoInfo.fps));});
player.addEventListener('error',()=>status('검수 영상을 불러오지 못했습니다. 서버와 영상 파일을 확인해 주세요.',true));
if(player.requestVideoFrameCallback){const track=(_,meta)=>{if(videoInfo&&!player.seeking)showFrame(Math.round(meta.mediaTime*videoInfo.fps));player.requestVideoFrameCallback(track);};player.requestVideoFrameCallback(track);}
$('speed').addEventListener('change',()=>{player.playbackRate=Number($('speed').value);});
$('contextStart').addEventListener('click',()=>{if(selected)seek((selected.start_s??0)*videoInfo.fps);});
$('proposalTime').addEventListener('click',()=>{if(selected)seek((selected.spark?.suggested_interval_s?.[1]??selected.representative_t_s??selected.triggers?.[0]?.t_s??selected.start_s??0)*videoInfo.fps);});
$('fullscreen').addEventListener('click',()=>{player.requestFullscreen?.().catch(e=>status(e.message,true));});
document.querySelectorAll('[data-camera]').forEach(b=>{if(b.tagName!=='BUTTON')return;b.addEventListener('click',()=>{document.querySelectorAll('.view-tabs button').forEach(x=>x.classList.toggle('active',x===b));$('viewport').dataset.camera=b.dataset.camera;$('cameraLabel').textContent=b.dataset.camera==='all'?'헤드 / 왼손 / 오른손':`${b.textContent} 확대`;});});
document.addEventListener('keydown',event=>{const tag=document.activeElement?.tagName;if(/INPUT|TEXTAREA|SELECT/.test(tag))return;if(event.code==='Space'&&tag!=='BUTTON'){event.preventDefault();togglePlayback();}if(['ArrowLeft','ArrowRight'].includes(event.key)){event.preventDefault();seek(currentFrame+(event.key==='ArrowLeft'?-1:1)*(event.shiftKey?15:1));}});
window.addEventListener('beforeunload',event=>{if(dirty){event.preventDefault();event.returnValue='';}});

// Optional agent navigation/read-back only: user verdicts are never auto-saved.
function registerTools(){const context=document.modelContext;if(!context?.registerTool)return;const life=new AbortController();const tools=[
  {name:'get_umi_review_state',description:'Read assistant candidates and separately saved user verdicts. Does not label or save anything.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true,untrustedContentHint:true},execute:()=>({selected_id:selected?.id,video_number:videoInfo?.number,frame:currentFrame,revision:session.review.revision,candidates:allCandidates(),user_records:session.review.records})},
  {name:'select_umi_candidate',description:'Navigate to an existing candidate for inspection. Does not save a verdict; fails if unsaved edits exist.',inputSchema:{type:'object',properties:{id:{type:'string'}},required:['id'],additionalProperties:false},annotations:{readOnlyHint:false},execute:input=>{if(!input||typeof input.id!=='string'||dirty)throw new Error('Valid candidate id and no unsaved edits required');if(!selectCandidate(input.id))throw new Error('Candidate not found');return {selected_id:selected.id,video_number:selected.video_number};}}
];for(const tool of tools){try{Promise.resolve(context.registerTool(tool,{signal:life.signal})).catch(()=>{});}catch{}}window.addEventListener('pagehide',()=>life.abort(),{once:true});}

$('authorName').focus();
try{await switchDataset('legacy');await refreshJobs();registerTools();status('작성자 이름을 입력한 뒤 검수하거나 HF URL로 자동 분석을 시작하세요.');}catch(error){status(`불러오기 실패: ${error.message}`,true);}
const jobTimer=setInterval(()=>refreshJobs().catch(()=>{}),4000);window.addEventListener('pagehide',()=>clearInterval(jobTimer),{once:true});
