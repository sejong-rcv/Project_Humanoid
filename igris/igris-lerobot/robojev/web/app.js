"use strict";

(() => {
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const ACTIVE = new Set(["queued", "preparing", "inferencing"]);
  const STATUS = { queued: "대기 중", preparing: "장면 준비 중", inferencing: "모델 추론 중", complete: "추론 완료", error: "추론 오류" };
  const IMAGE_EXT = /\.(jpe?g|png|webp)$/i;
  const VIDEO_EXT = /\.(mp4|mov|webm|mkv|avi)$/i;
  const MAX_IMAGE = 20 * 1024 * 1024;
  const MAX_TOTAL = 512 * 1024 * 1024;
  const state = {
    evaluation: null, selectedEpisode: null, selectedFrame: 0, mediaMode: "video",
    mode: "video", analysis: "timeline", video: null, frames: [], left: null, right: null,
    activeJob: null, selectedJob: null, jobs: [], episodeJobs: new Map(),
    pending: false, pollTimer: null, pollFailures: 0, health: null, objectUrls: new Map(), timelineView: null,
    requestedJob: new URLSearchParams(location.search).get("job"),
  };

  function el(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined && content !== null) node.textContent = String(content);
    return node;
  }
  function button(label, className, action, ariaLabel) {
    const node = el("button", className, label);
    node.type = "button";
    if (ariaLabel) node.setAttribute("aria-label", ariaLabel);
    node.addEventListener("click", action);
    return node;
  }
  function validProbability(value) { return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1; }
  function percent(value, digits = 1) { return validProbability(value) ? (value * 100).toFixed(digits) : "—"; }
  function seconds(value, digits = 1) { return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(digits)}초` : "—"; }
  function threshold() { return state.evaluation?.threshold ?? 0.5; }
  function episodeName(index) { return `Episode ${String(index).padStart(3, "0")}`; }
  function announce(message) { $("#app-announcement").textContent = message; }
  function jobMessage(job) {
    const messages = {
      "Waiting for the inference worker": "앞선 작업이 끝나면 추론을 시작합니다.",
      "Validating media and preparing 10 frames": "입력을 확인하고 시간순 프레임 10장을 준비합니다.",
      "RoboJev is evaluating task completion": "RoboJev가 장면과 작업 지시를 함께 평가하고 있습니다.",
      "Evaluation complete": "모델 평가를 완료했습니다.",
      "Evaluation failed": "평가 중 오류가 발생했습니다.",
      "Interrupted by a server restart": "서버가 다시 시작되어 추론이 중단되었습니다.",
      "Server stopped before inference": "추론이 끝나기 전에 서버가 종료되었습니다.",
    };
    return messages[job.message] || job.message || "";
  }
  function jobTime(value) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "" : new Intl.DateTimeFormat("ko-KR", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false }).format(date);
  }
  function image(url, alt, className = "") {
    const node = el("img", className);
    node.src = url;
    node.alt = alt;
    node.loading = "lazy";
    node.addEventListener("error", () => { node.alt = `${alt} · 이미지를 불러오지 못했습니다`; }, { once: true });
    return node;
  }
  function objectUrl(file) {
    if (!state.objectUrls.has(file)) state.objectUrls.set(file, URL.createObjectURL(file));
    return state.objectUrls.get(file);
  }
  function releaseUnusedUrls() {
    const kept = new Set([state.video, state.left, state.right, ...state.frames].filter(Boolean));
    for (const [file, url] of state.objectUrls) if (!kept.has(file)) { URL.revokeObjectURL(url); state.objectUrls.delete(file); }
  }
  async function api(path, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), options.body instanceof FormData ? 10 * 60 * 1000 : 20000);
    try {
      const response = await fetch(path, { ...options, signal: controller.signal, headers: { ...(options.method === "POST" ? { "X-RoboJev-Request": "1" } : {}), ...(options.headers || {}) } });
      let data;
      try { data = await response.json(); } catch { throw new Error(`서버 응답을 읽지 못했습니다. (${response.status})`); }
      if (!response.ok) {
        let detail = data.detail || data.error || `요청을 처리하지 못했습니다. (${response.status})`;
        if (Array.isArray(detail)) detail = detail.map(item => item.msg || "입력을 확인해주세요.").join(" ");
        throw new Error(typeof detail === "string" ? detail : "요청을 처리하지 못했습니다. 입력을 확인해주세요.");
      }
      return data;
    } catch (error) {
      if (error.name === "AbortError") throw new Error("서버 응답이 지연되고 있습니다. 잠시 후 다시 확인해주세요.");
      if (error instanceof TypeError) throw new Error("서버에 연결하지 못했습니다. 연결 상태를 확인해주세요.");
      throw error;
    } finally { clearTimeout(timer); }
  }

  function setTab(name, moveFocus = false) {
    for (const tab of $$("[data-tab]")) {
      const active = tab.dataset.tab === name;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && moveFocus) tab.focus();
    }
    $("#panel-evaluation").hidden = name !== "evaluation";
    $("#panel-inference").hidden = name !== "inference";
  }

  async function loadHealth() {
    try {
      const status = await api("/api/status");
      state.health = status;
      $("#model-health").className = `model-health ${status.model_online ? "online" : "offline"}`;
      $("#model-health-label").textContent = status.model_online ? "모델 연결됨" : "모델 연결 대기";
      $("#device-label").textContent = typeof status.device === "string" ? status.device : "";
      $("#model-name").textContent = typeof status.model === "string" ? status.model.replace(/^.*\//, "") : "RoboJev";
    } catch {
      state.health = { ...(state.health || {}), model_online: false };
      $("#model-health").className = "model-health offline";
      $("#model-health-label").textContent = "연결 확인 필요";
    } finally { updateActionAvailability(); }
  }

  async function loadEvaluation() {
    $("#evaluation-loading").hidden = false;
    $("#evaluation-error").hidden = true;
    try {
      const data = await api("/api/evaluation");
      state.evaluation = data;
      const episodes = data.episodes || [];
      state.selectedEpisode = episodes.find(row => row.episode_index === state.selectedEpisode?.episode_index) || episodes[0] || null;
      $("#tab-count").textContent = String(episodes.length);
      $("#dataset-name").textContent = data.dataset_id || "평가 데이터";
      $("#episode-count").textContent = `${episodes.length}개 기록`;
      $("#footer-threshold").textContent = String(threshold());
      const meta = $("#run-meta");
      meta.replaceChildren();
      if (data.run_id) meta.append(el("span", "", `RUN ${data.run_id}`));
      if (data.seed !== null && data.seed !== undefined) meta.append(el("span", "", `SEED ${data.seed}`));
      meta.append(el("span", "", `THRESHOLD ${threshold()}`));
      renderSummary(); renderEpisodes(); renderEpisode();
      $("#evaluation-content").hidden = false;
    } catch (error) {
      $("#evaluation-error-text").textContent = error.message;
      $("#evaluation-error").hidden = false;
    } finally { $("#evaluation-loading").hidden = true; }
  }

  function renderSummary() {
    const data = state.evaluation;
    const episodes = data.episodes || [];
    const summary = data.summary || {};
    const scored = episodes.filter(row => validProbability(row.probability));
    const successes = summary.predicted_success_count ?? scored.filter(row => row.probability >= threshold()).length;
    const completed = summary.completed_count ?? scored.length;
    const count = summary.selected_count ?? episodes.length;
    const errors = summary.error_count ?? episodes.filter(row => row.status === "error" || row.error).length;
    const rate = completed ? successes / completed : null;
    const mean = scored.length ? scored.reduce((total, row) => total + row.probability, 0) / scored.length : null;
    const items = [
      { label: "평가 에피소드", value: String(count), unit: "개", note: `${completed}개 평가 완료`, tone: "" },
      { label: "완료로 추정된 수행", value: String(successes), unit: `/ ${completed}`, note: validProbability(rate) ? `모델 추정 비율 ${percent(rate)}%` : "평가 완료된 결과가 없습니다", tone: "mint", highlight: true },
      { label: "평균 성공 확률", value: percent(mean), unit: validProbability(mean) ? "%" : "", note: "평가 완료된 에피소드의 P(done) 평균", tone: "" },
      { label: "평가 오류", value: String(errors), unit: "개", note: errors ? "추론하지 못한 입력 · 수행 실패와 구분" : "완료된 평가의 오류 없음", tone: errors ? "amber" : "" },
    ];
    const container = $("#summary-grid"); container.replaceChildren();
    for (const item of items) {
      const card = el("div", `summary-card${item.highlight ? " highlight" : ""}`);
      const value = el("div", `summary-value ${item.tone}`, item.value);
      value.append(el("span", "", item.unit));
      card.append(el("div", "summary-label", item.label), value, el("p", "summary-description", item.note));
      container.append(card);
    }
  }

  function renderEpisodes() {
    const list = $("#episode-list"); const preserveFocus = list.contains(document.activeElement); list.replaceChildren();
    for (const episode of state.evaluation.episodes || []) {
      const selected = episode.episode_index === state.selectedEpisode?.episode_index;
      const probability = episode.probability;
      const success = validProbability(probability) && probability >= threshold();
      const item = button("", `episode-item${selected ? " selected" : ""}`, () => {
        state.selectedEpisode = episode; state.selectedFrame = 0; state.mediaMode = episode.video_url ? "video" : "frame";
        renderEpisodes(); renderEpisode();
        announce(`${episodeName(episode.episode_index)} 선택됨`);
      }, `${episodeName(episode.episode_index)}, ${validProbability(probability) ? `성공 확률 ${percent(probability)}퍼센트` : "평가 결과 없음"}`);
      item.setAttribute("aria-pressed", String(selected));
      const thumb = episode.frames?.find(frame => frame.role === "main")?.url || episode.contact_sheet_url;
      if (thumb) item.append(image(thumb, `${episodeName(episode.episode_index)} 수행 장면`, "episode-thumb"));
      else item.append(el("div", "episode-thumb"));
      const info = el("div", "episode-info");
      const top = el("div", "episode-topline");
      top.append(el("span", "episode-name", episodeName(episode.episode_index)), el("span", `episode-score${success ? "" : " uncertain"}`, validProbability(probability) ? `${percent(probability)}%` : "—"));
      const meter = el("div", "mini-meter");
      const fill = el("span", success ? "" : "uncertain"); fill.style.width = `${validProbability(probability) ? probability * 100 : 0}%`; meter.append(fill);
      const caption = el("div", "episode-caption"); caption.append(el("span", "", validProbability(probability) ? success ? "완료 추정" : "미완료 추정" : "평가 결과 없음"), el("span", "", seconds(episode.duration_seconds)));
      info.append(top, meter, caption); item.append(info); list.append(item);
    }
    if (!list.childElementCount) list.append(el("p", "empty-history", "저장된 평가 결과가 없습니다."));
    if (preserveFocus) $(".episode-item.selected", list)?.focus({ preventScroll: true });
  }

  function scoreCard(probability, caption = "기록된 모델 평가", inferredThreshold = threshold()) {
    const known = validProbability(probability);
    const success = known && probability >= inferredThreshold;
    const card = el("div", `score-card${success ? "" : " uncertain"}`);
    card.append(el("div", "score-eyebrow", `${caption} · P(done)`));
    const number = el("div", "probability", percent(probability));
    if (known) number.append(el("span", "", "%"));
    card.append(number, el("div", "decision-label", known ? success ? "✓  작업 완료 추정" : "○  작업 미완료 추정" : "평가 결과 없음"));
    const meter = el("div", "score-meter");
    const fill = el("span", "score-fill"); fill.style.width = `${known ? probability * 100 : 0}%`;
    const marker = el("span", "score-marker"); marker.style.left = `${inferredThreshold * 100}%`;
    meter.append(fill, marker);
    const scale = el("div", "score-scale"); scale.append(el("span", "", "0"), el("span", "", `기준 ${inferredThreshold}`), el("span", "", "1"));
    card.append(meter, scale, el("p", "score-footnote", "시각적 장면과 작업 지시를 바탕으로 한 모델의 판단입니다."));
    return card;
  }

  function cameraName(frame) {
    const camera = frame.camera || "";
    if (/left/i.test(camera)) return "왼손 시점";
    if (/right/i.test(camera)) return "오른손 시점";
    if (frame.role === "main" || /head/i.test(camera)) return "주 카메라";
    return "보조 시점";
  }
  function frameTime(frame) { return typeof frame.episode_timestamp === "number" ? `${frame.episode_timestamp.toFixed(2)}s` : ""; }
  function showFrame(frame, index) {
    const title = `${cameraName(frame)}${frame.role === "main" ? ` · 프레임 ${String(index + 1).padStart(2, "0")}` : " · 마지막 장면"}`;
    $("#frame-dialog-title").textContent = title;
    $("#dialog-image").src = frame.url;
    $("#dialog-image").alt = title;
    $("#dialog-caption").textContent = frameTime(frame) ? `에피소드 내 시각 ${frameTime(frame)}` : "모델에 전달된 입력 이미지";
    $("#frame-dialog").showModal();
  }
  function framesView(frames, onSelect = showFrame, selected = -1) {
    const wrapper = el("div", "frames-section");
    const main = frames.filter(frame => frame.role === "main");
    const auxiliary = frames.filter(frame => frame.role !== "main");
    if (main.length) {
      const heading = el("div", "filmstrip-heading"); heading.append(el("h4", "", `추론 입력 · ${main.length}개 프레임`), el("span", "", "시간순 →")); wrapper.append(heading);
      const strip = el("div", "filmstrip");
      main.forEach((frame, index) => {
        const btn = button("", `frame-button${selected === index ? " selected" : ""}`, () => onSelect(frame, index), `프레임 ${index + 1}${frameTime(frame) ? `, ${frameTime(frame)}` : ""} 보기`);
        btn.append(image(frame.url, `주 카메라 프레임 ${index + 1}`));
        const label = el("span", "frame-label"); label.append(el("span", "", String(index + 1).padStart(2, "0")), el("span", "", frameTime(frame))); btn.append(label); strip.append(btn);
      }); wrapper.append(strip);
    }
    if (auxiliary.length) {
      const views = el("div", "aux-views");
      auxiliary.forEach((frame, index) => {
        const btn = button("", "aux-view", () => showFrame(frame, index), `${cameraName(frame)} 마지막 장면 크게 보기`);
        const info = el("div", ""); info.append(el("strong", "", cameraName(frame)), el("span", "", `마지막 장면${frameTime(frame) ? ` · ${frameTime(frame)}` : ""}`));
        btn.append(image(frame.url, `${cameraName(frame)} 마지막 장면`), info); views.append(btn);
      }); wrapper.append(views);
    }
    return wrapper;
  }
  function fact(label, value) { const node = el("span", "", label); node.append(el("strong", "", value)); return node; }

  function renderEpisode() {
    const root = $("#episode-detail"); root.replaceChildren();
    const episode = state.selectedEpisode;
    if (!episode) { root.append(el("p", "empty-history", "확인할 에피소드를 선택하세요.")); return; }
    const top = el("div", "detail-topline");
    const title = el("div", "detail-title"); title.append(el("h3", "", episodeName(episode.episode_index)), el("span", "recorded-tag", "저장된 평가"));
    const position = state.evaluation.episodes.indexOf(episode) + 1;
    top.append(title, el("span", "detail-number", `${String(position).padStart(2, "0")} / ${String(state.evaluation.episodes.length).padStart(2, "0")}`)); root.append(top);
    const main = el("div", "detail-main-grid");
    const media = el("div", "media-block"); media.id = "episode-media";
    main.append(media, scoreCard(episode.probability)); root.append(main); renderEpisodeMedia();
    const task = el("div", "task-block"); task.append(el("div", "task-label", "TASK INSTRUCTION"), el("p", "task-text", episode.task));
    const facts = el("div", "detail-facts"); facts.append(fact("수행 시간", seconds(episode.duration_seconds)), fact("추론 시간", seconds(episode.elapsed_seconds, 2)), fact("입력 이미지", `${episode.frames?.length || 0}장`)); task.append(facts); root.append(task);
    const framesContainer = el("div", ""); framesContainer.id = "episode-frames"; root.append(framesContainer); renderEpisodeFrames();
    const rerun = el("div", "rerun-section");
    const row = el("div", "rerun-row"); row.append(el("p", "", "동일한 작업 지시와 입력으로\n현재 모델의 결과를 다시 확인하세요."));
    const rerunButton = button("같은 입력으로 다시 추론 ↗", "button secondary", () => rerunEpisode(episode)); rerunButton.id = "rerun-button"; rerunButton.disabled = state.pending; row.append(rerunButton);
    if (episode.video_url) {
      const timelineRow = el("div", "episode-timeline-action");
      const copy = el("div", ""); copy.append(el("strong", "", "언제 작업을 완료했을까요?"), el("p", "", "이 영상을 매 프레임 평가하고 재생 위치에 맞춰 확률을 확인하세요."));
      const timelineButton = button("영상 완료 시점 분석 ↗", "button primary", () => analyseEpisodeTimeline(episode));
      timelineButton.id = "timeline-episode-button"; timelineButton.disabled = state.pending;
      timelineRow.append(copy, timelineButton); rerun.append(timelineRow);
    }
    const output = el("div", "rerun-output"); output.id = "rerun-output"; output.hidden = true; output.setAttribute("aria-live", "polite");
    const availability = el("p", "inference-availability"); availability.id = "episode-model-availability"; availability.hidden = true;
    rerun.append(row, availability, output); root.append(rerun); renderRerun(); updateActionAvailability();
  }
  function renderEpisodeMedia() {
    const root = $("#episode-media"); if (!root) return;
    const episode = state.selectedEpisode;
    const mainFrames = (episode.frames || []).filter(frame => frame.role === "main");
    const selected = mainFrames[state.selectedFrame] || mainFrames[0];
    const videoMode = state.mediaMode === "video" && episode.video_url;
    root.replaceChildren();
    const stage = el("div", "media-stage");
    if (videoMode) { const video = el("video", ""); video.src = episode.video_url; video.controls = true; video.playsInline = true; video.preload = "metadata"; if (selected?.url) video.poster = selected.url; video.setAttribute("aria-label", `${episodeName(episode.episode_index)} 수행 영상`); stage.append(video); }
    else if (selected) { const img = image(selected.url, `${episodeName(episode.episode_index)} 주 카메라 프레임 ${state.selectedFrame + 1}`); img.loading = "eager"; stage.append(img, el("span", "media-label", `HEAD CAMERA / FRAME ${String(state.selectedFrame + 1).padStart(2, "0")}`)); }
    else stage.append(el("p", "media-placeholder", "표시할 수행 장면이 없습니다."));
    const controls = el("div", "media-controls"); controls.append(el("span", "media-caption", videoMode ? "주 카메라 · 에피소드 영상" : `주 카메라${selected && frameTime(selected) ? ` · ${frameTime(selected)}` : ""}`));
    if (episode.video_url) {
      const toggle = el("div", "media-toggle");
      for (const [mode, text] of [["video", "영상"], ["frame", "프레임"]]) {
        const btn = button(text, videoMode === (mode === "video") ? "active" : "", () => { state.mediaMode = mode; renderEpisodeMedia(); renderEpisodeFrames(); });
        btn.setAttribute("aria-pressed", String(videoMode === (mode === "video"))); toggle.append(btn);
      } controls.append(toggle);
    }
    root.append(stage, controls);
  }
  function renderEpisodeFrames() {
    const container = $("#episode-frames"); if (!container) return;
    container.replaceChildren(framesView(state.selectedEpisode.frames || [], (_frame, index) => {
      state.selectedFrame = index; state.mediaMode = "frame"; renderEpisodeMedia(); renderEpisodeFrames();
      const selected = $(".frame-button.selected", container); if (selected) selected.focus({ preventScroll: true });
    }, state.mediaMode === "frame" || !state.selectedEpisode.video_url ? state.selectedFrame : -1));
  }

  function setPending(value) {
    state.pending = value;
    $("#input-fieldset").disabled = value;
    updateActionAvailability();
    $("#main-dropzone").setAttribute("aria-disabled", String(value));
  }
  function updateActionAvailability() {
    const offline = state.health?.model_online !== true;
    for (const id of ["submit-inference", "rerun-button", "timeline-episode-button"]) {
      const node = document.getElementById(id);
      if (node) { node.disabled = state.pending || offline; node.title = offline ? "모델 서버가 연결되면 추론을 시작할 수 있습니다." : ""; }
    }
    $("#submit-inference span").textContent = state.pending ? "추론 진행 중" : offline ? "모델 연결 대기" : "추론 시작";
    for (const id of ["inference-availability", "episode-model-availability"]) {
      const node = document.getElementById(id);
      if (node) { node.hidden = !offline; node.textContent = state.health ? "모델 연결 대기 중입니다. 파일 선택과 저장된 결과의 영상 재생은 계속 사용할 수 있습니다." : "모델 연결을 확인하고 있습니다. 파일을 먼저 선택할 수 있습니다."; }
    }
  }
  function setFormError(message = "") { $("#form-error").textContent = message; $("#form-error").hidden = !message; }
  function setMode(mode) {
    if (state.pending) return;
    state.mode = mode;
    const video = mode === "video";
    $("#mode-video").classList.toggle("selected", video); $("#mode-video").setAttribute("aria-pressed", String(video));
    $("#mode-frames").classList.toggle("selected", !video); $("#mode-frames").setAttribute("aria-pressed", String(!video));
    $("#drop-title").textContent = video ? "영상을 여기에 놓으세요" : "프레임 이미지를 여기에 놓으세요";
    $("#drop-description").textContent = video ? "MP4, MOV, WebM, MKV, AVI · 최대 10분" : "JPG, PNG, WebP · 시간순 이미지 10장";
    $("#drop-limit").textContent = video ? "전체 업로드 최대 512 MB" : "장당 최대 20 MB · 2,400만 화소";
    const input = $("#main-file-input"); input.multiple = !video; input.accept = video ? "video/mp4,video/quicktime,video/webm,video/x-matroska,video/x-msvideo,.mp4,.mov,.webm,.mkv,.avi" : "image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp";
    syncAnalysisControls(); setFormError(); renderSelectedFiles();
  }
  function isTimelineInput() { return state.mode === "video" && state.analysis === "timeline"; }
  function syncAnalysisControls() {
    const timeline = isTimelineInput();
    $("#video-analysis-options").hidden = state.mode !== "video";
    $("#timeline-step-label").hidden = !timeline;
    $("#timeline-input-note").hidden = !timeline;
    $("#timeline-limit-note").hidden = !timeline;
    $("#auxiliary-inputs").hidden = timeline;
    $("#input-help").textContent = timeline ? "영상을 재생하며 시점별 작업 완료 확률을 확인합니다." : state.mode === "video" ? "영상의 처음부터 끝까지 10장을 선택해 마지막 시점의 완료 여부를 평가합니다." : "시간순으로 10장을 추가하세요. 선택 후 순서를 바꿀 수 있습니다.";
    $(".inference-grid").classList.toggle("timeline-layout", timeline || Boolean(state.timelineView));
  }
  function validateImage(file) {
    if (!IMAGE_EXT.test(file.name)) return `${file.name}: JPG, PNG 또는 WebP 이미지를 선택해주세요.`;
    if (!file.size) return `${file.name}: 비어 있는 파일입니다.`;
    if (file.size > MAX_IMAGE) return `${file.name}: 이미지는 장당 20 MB 이하여야 합니다.`;
    return null;
  }
  function totalSize(proposed = {}) {
    const inputs = { video: state.video, frames: state.frames, left: state.left, right: state.right, ...proposed };
    return [...(state.mode === "video" ? [inputs.video] : inputs.frames), ...(isTimelineInput() ? [] : [inputs.left, inputs.right])].filter(Boolean).reduce((total, file) => total + file.size, 0);
  }
  function addMainFiles(files) {
    if (state.pending || !files.length) return;
    let error;
    if (state.mode === "video") {
      if (files.length !== 1) error = "영상은 한 번에 1개만 선택해주세요.";
      else if (!VIDEO_EXT.test(files[0].name)) error = "MP4, MOV, WebM, MKV 또는 AVI 영상을 선택해주세요.";
      else if (!files[0].size) error = "비어 있는 영상 파일입니다.";
      else if (totalSize({ video: files[0] }) > MAX_TOTAL) error = "전체 업로드 크기는 512 MB 이하여야 합니다.";
      if (!error) state.video = files[0];
    } else {
      error = files.map(validateImage).find(Boolean);
      if (!error && state.frames.length + files.length > 10) error = `프레임은 정확히 10장이 필요합니다. 현재 ${state.frames.length}장에 ${files.length}장을 추가할 수 없습니다.`;
      if (!error && totalSize({ frames: [...state.frames, ...files] }) > MAX_TOTAL) error = "전체 업로드 크기는 512 MB 이하여야 합니다.";
      if (!error) state.frames.push(...files);
    }
    setFormError(error || ""); if (!error) { renderSelectedFiles(); releaseUnusedUrls(); announce(state.mode === "video" ? "영상이 선택되었습니다." : `${state.frames.length}개의 프레임이 선택되었습니다.`); }
  }
  function addAuxiliary(side, file) {
    if (state.pending || !file) return;
    const error = validateImage(file) || (totalSize({ [side]: file }) > MAX_TOTAL ? "전체 업로드 크기는 512 MB 이하여야 합니다." : null);
    setFormError(error || "");
    if (!error) { state[side] = file; renderAuxiliary(side); releaseUnusedUrls(); }
  }
  function renderSelectedFiles() {
    const list = $("#selected-files"); list.replaceChildren();
    const summary = $("#selection-summary"); summary.replaceChildren();
    const files = state.mode === "video" ? (state.video ? [state.video] : []) : state.frames;
    summary.hidden = !files.length;
    if (files.length) {
      summary.append(el("span", "", state.mode === "video" ? "선택한 영상" : "선택 순서가 추론 순서입니다"), el("strong", "", state.mode === "video" ? `${(state.video.size / 1024 / 1024).toFixed(1)} MB` : `${files.length} / 10장`));
    }
    if (state.mode === "video" && state.video) {
      const card = el("div", "video-selection");
      const video = el("video", ""); video.src = objectUrl(state.video); video.controls = true; video.preload = "metadata"; video.playsInline = true; video.setAttribute("aria-label", "선택한 영상 미리보기");
      video.addEventListener("loadedmetadata", () => { if (video.duration > 600) setFormError("영상은 10분 이하여야 합니다. 짧은 수행 구간을 선택해주세요."); });
      const caption = el("div", "video-file-caption"); caption.append(el("span", "", state.video.name), button("×", "icon-button", () => { state.video = null; renderSelectedFiles(); releaseUnusedUrls(); setFormError(); }, "선택한 영상 제거"));
      card.append(video, caption); list.append(card);
    }
    if (state.mode === "frames") state.frames.forEach((file, index) => {
      const card = el("div", "upload-frame"); card.append(image(objectUrl(file), `선택한 프레임 ${index + 1}: ${file.name}`));
      card.append(button("×", "icon-button remove-file", () => { state.frames.splice(index, 1); renderSelectedFiles(); releaseUnusedUrls(); setFormError(); }, `프레임 ${index + 1} 제거`));
      const name = el("p", "file-name", file.name); name.title = file.name; card.append(name);
      const controls = el("div", "upload-frame-controls"); controls.append(el("span", "file-index", String(index + 1).padStart(2, "0")));
      const move = direction => { const next = index + direction; [state.frames[index], state.frames[next]] = [state.frames[next], state.frames[index]]; renderSelectedFiles(); const btn = $$(".upload-frame-controls", list)[next]?.querySelector(direction < 0 ? ".move-earlier" : ".move-later"); if (btn && !btn.disabled) btn.focus(); announce(`프레임을 ${next + 1}번째로 이동했습니다.`); };
      const earlier = button("←", "icon-button move-earlier", () => move(-1), `프레임 ${index + 1} 앞으로 이동`); earlier.disabled = index === 0;
      const later = button("→", "icon-button move-later", () => move(1), `프레임 ${index + 1} 뒤로 이동`); later.disabled = index === state.frames.length - 1;
      controls.append(earlier, later); card.append(controls); list.append(card);
    });
  }
  function renderAuxiliary(side) {
    const container = $(`#${side}-view-preview`); container.replaceChildren();
    $(`#choose-${side}`).hidden = Boolean(state[side]);
    if (!state[side]) return;
    const label = side === "left" ? "왼손 시점" : "오른손 시점";
    const preview = el("div", "view-preview"); preview.append(image(objectUrl(state[side]), label), el("p", "", state[side].name), button("×", "icon-button remove-file", () => { state[side] = null; renderAuxiliary(side); releaseUnusedUrls(); setFormError(); }, `${label} 제거`)); container.append(preview);
  }

  async function submitInference(event) {
    event.preventDefault(); if (state.pending) return;
    if (state.health?.model_online !== true) { setFormError("모델 연결 대기 중입니다. 연결되면 추론을 시작할 수 있습니다."); return; }
    const task = $("#task-input").value.trim();
    let error = !task ? "수행할 작업 설명을 입력해주세요." : "";
    if (!error && state.mode === "video" && !state.video) error = "수행 영상 1개를 선택해주세요.";
    if (!error && state.mode === "frames" && state.frames.length !== 10) error = `시간순 프레임 10장이 필요합니다. 현재 ${state.frames.length}장입니다.`;
    if (!error && totalSize() > MAX_TOTAL) error = "전체 업로드 크기는 512 MB 이하여야 합니다.";
    const video = $("#selected-files video");
    if (!error && video && Number.isFinite(video.duration) && video.duration > 600) error = "영상은 10분 이하여야 합니다. 짧은 수행 구간을 선택해주세요.";
    setFormError(error); if (error) { $("#form-error").scrollIntoView({ block: "nearest", behavior: "smooth" }); return; }
    const form = new FormData(); form.append("task", task);
    if (state.mode === "video") form.append("video", state.video); else state.frames.forEach(file => form.append("frames", file));
    form.append("analysis", isTimelineInput() ? "timeline" : "single");
    if (isTimelineInput()) form.append("timeline_step", $("#timeline-step").value);
    else { if (state.left) form.append("left_view", state.left); if (state.right) form.append("right_view", state.right); }
    setPending(true); renderUploading();
    try { const job = await api("/api/jobs", { method: "POST", body: form }); acceptJob(job); }
    catch (error) { setPending(false); setFormError(error.message); renderSubmissionError(error.message); }
  }
  async function rerunEpisode(episode) {
    if (state.pending || state.health?.model_online !== true) return;
    setPending(true);
    const output = $("#rerun-output"); output.hidden = false; output.replaceChildren(el("p", "job-pending-inline", "동일한 입력으로 추론을 요청하고 있습니다."));
    try { const job = await api(`/api/jobs/episode/${encodeURIComponent(episode.episode_index)}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }); acceptJob(job); }
    catch (error) { setPending(false); const current = $("#rerun-output"); if (state.selectedEpisode?.episode_index === episode.episode_index && current) { current.replaceChildren(el("p", "inline-error", error.message)); current.hidden = false; } announce(error.message); }
  }
  async function analyseEpisodeTimeline(episode) {
    if (state.pending || state.health?.model_online !== true) return;
    setPending(true); setTab("inference"); renderUploading();
    try {
      const job = await api(`/api/jobs/episode/${encodeURIComponent(episode.episode_index)}/timeline`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ timeline_step: "frame" }) });
      acceptJob(job); $("#inference-result").scrollIntoView({ block: "start", behavior: "smooth" });
    } catch (error) { setPending(false); renderSubmissionError(error.message); announce(error.message); }
  }
  function acceptJob(job) {
    updateJob(job); selectJobId(job.id);
    if (ACTIVE.has(job.status)) { state.activeJob = job.id; state.pollFailures = 0; setPending(true); schedulePoll(350); }
    else setPending(false);
    renderJobResult(job); renderHistory(); renderRerun(); announce(STATUS[job.status] || "추론 요청이 접수되었습니다.");
    if (job.analysis === "timeline") $("#inference-result").scrollIntoView({ block: "start", behavior: "smooth" });
  }
  function selectJobId(id) {
    state.selectedJob = id;
    const url = new URL(location.href); url.searchParams.set("job", id);
    history.replaceState(null, "", url);
  }
  function updateJob(job) {
    const index = state.jobs.findIndex(item => item.id === job.id);
    if (index >= 0) state.jobs[index] = job; else state.jobs.unshift(job);
    state.jobs.sort((a, b) => new Date(b.created_at) - new Date(a.created_at)); state.jobs = state.jobs.slice(0, 20);
    if (job.source === "episode" && job.episode_index !== null && job.analysis !== "timeline") {
      const previous = state.episodeJobs.get(job.episode_index);
      if (!previous || new Date(job.created_at) >= new Date(previous.created_at)) state.episodeJobs.set(job.episode_index, job);
    }
  }
  function schedulePoll(delay) { clearTimeout(state.pollTimer); if (state.activeJob) state.pollTimer = setTimeout(pollJob, delay); }
  async function pollJob() {
    const id = state.activeJob; if (!id) return;
    try {
      const previous = state.jobs.find(item => item.id === id);
      const job = await api(`/api/jobs/${encodeURIComponent(id)}`); if (state.activeJob !== id) return;
      const recovered = state.pollFailures > 0;
      updateJob(job); state.pollFailures = 0;
      if (recovered || previous?.status !== job.status || previous?.message !== job.message || previous?.progress?.completed !== job.progress?.completed || previous?.result?.timeline?.points?.length !== job.result?.timeline?.points?.length) {
        if (state.selectedJob === id) renderJobResult(job);
        renderHistory(); renderRerun(); if (previous?.status !== job.status) announce(STATUS[job.status] || job.status);
      }
      if (ACTIVE.has(job.status)) schedulePoll(350);
      else { state.activeJob = null; setPending(false); renderHistory(); renderRerun(); if (state.selectedJob === id) renderJobResult(job); }
    } catch (error) {
      if (state.activeJob !== id) return;
      state.pollFailures += 1;
      const current = state.jobs.find(item => item.id === id);
      if (state.selectedJob === id && current) renderJobResult(current, "연결 상태를 다시 확인하고 있습니다.");
      if (state.selectedJob === id) {
        const node = $("#poll-connection-message"); if (node) node.textContent = `${error.message} 상태는 자동으로 다시 확인합니다.`;
      }
      schedulePoll(Math.min(5000, 750 * state.pollFailures));
    }
  }
  async function loadJobs() {
    try {
      const data = await api("/api/jobs");
      for (const job of data.jobs || []) updateJob(job);
      if (state.requestedJob) {
        const requested = state.requestedJob; state.requestedJob = null;
        if (/^[0-9a-f]{32}$/.test(requested)) {
          try {
            const job = state.jobs.find(item => item.id === requested) || await api(`/api/jobs/${encodeURIComponent(requested)}`);
            updateJob(job); selectJobId(job.id); setTab("inference"); renderJobResult(job);
            requestAnimationFrame(() => $("#inference-result").scrollIntoView({ block: "start" }));
          } catch (error) { setTab("inference"); renderSubmissionError(`요청한 추론 기록을 열지 못했습니다. ${error.message}`); }
        }
      }
      if (!state.activeJob) {
        const active = state.jobs.find(job => ACTIVE.has(job.status));
        if (active) { state.activeJob = active.id; state.selectedJob = state.selectedJob || active.id; setPending(true); schedulePoll(350); }
      }
      if (!state.selectedJob) state.selectedJob = state.jobs.find(job => job.result?.kind === "timeline")?.id || null;
      renderHistory(); renderRerun();
      if (state.selectedJob) { const job = state.jobs.find(item => item.id === state.selectedJob); if (job) renderJobResult(job); }
    } catch (error) {
      if (!state.jobs.length) $("#job-history").replaceChildren(el("p", "empty-history", `추론 기록을 불러오지 못했습니다. ${error.message}`));
    }
  }
  function renderHistory() {
    const root = $("#job-history"); const preserveFocus = root.contains(document.activeElement); root.replaceChildren();
    if (!state.jobs.length) { root.append(el("p", "empty-history", "아직 추론 기록이 없습니다.")); return; }
    for (const job of state.jobs.slice(0, 10)) {
      const selected = job.id === state.selectedJob;
      const active = ACTIVE.has(job.status);
      const success = validProbability(job.result?.probability) && job.result.probability >= 0.5;
      const item = button("", `history-item${selected ? " selected" : ""}`, async () => {
        selectJobId(job.id); renderJobResult(job); renderHistory();
        try { const fresh = await api(`/api/jobs/${encodeURIComponent(job.id)}`); updateJob(fresh); if (state.selectedJob === job.id) renderJobResult(fresh); renderHistory(); } catch (error) { announce(error.message); }
      }, `${job.source === "episode" ? episodeName(job.episode_index) : "업로드"}, ${job.task}, ${STATUS[job.status] || job.status}`);
      item.setAttribute("aria-pressed", String(selected));
      item.append(el("span", `history-item-dot ${active ? "active" : job.status}`));
      const timeline = job.analysis === "timeline" || job.result?.kind === "timeline";
      const info = el("div", "history-item-info"); info.append(el("strong", "", job.task || "추론 작업"), el("p", "", `${timeline ? "시간별 분석 · " : ""}${job.source === "episode" ? episodeName(job.episode_index) : "새 데이터"} · ${jobTime(job.created_at)}`)); item.append(info);
      const scoreLabel = timeline ? active ? `${job.progress?.completed || 0} / ${job.progress?.total || "—"}` : job.status === "error" ? "중단 · 결과 보기" : "재생하며 보기 ↗" : validProbability(job.result?.probability) ? `${percent(job.result.probability)}%` : STATUS[job.status] || job.status;
      item.append(el("span", `history-item-score ${active ? "active" : job.status === "error" ? "error" : success ? "" : "uncertain"}`, scoreLabel)); root.append(item);
    }
    if (preserveFocus) $(".history-item.selected", root)?.focus({ preventScroll: true });
  }

  function resultHeading(subtitle) { const heading = el("div", "panel-heading"); heading.append(el("h3", "", "추론 결과"), el("span", "section-kicker", subtitle)); return heading; }
  function renderUploading() {
    disposeTimeline();
    const root = $("#inference-result"); root.replaceChildren(resultHeading("UPLOAD"));
    const body = el("div", "job-state"); const header = el("div", "job-state-header"); header.append(el("span", "spinner"), el("strong", "", "데이터를 전송하고 있습니다")); body.append(header, el("p", "", "업로드가 끝나면 입력을 준비하고 모델 추론을 시작합니다.")); root.append(body); announce("데이터를 전송하고 있습니다.");
  }
  function renderSubmissionError(message) {
    disposeTimeline();
    const root = $("#inference-result"); root.replaceChildren(resultHeading("REQUEST ERROR"));
    const body = el("div", "job-state error"); body.append(el("div", "job-state-header", "요청을 전달하지 못했습니다"), el("p", "", message), el("p", "", "선택한 입력은 유지됩니다. 입력과 연결 상태를 확인한 뒤 다시 시도해주세요.")); root.append(body);
  }

  function disposeTimeline() {
    const view = state.timelineView;
    if (!view) return;
    view.video.pause();
    if (view.frameCallback !== null && view.video.cancelVideoFrameCallback) view.video.cancelVideoFrameCallback(view.frameCallback);
    if (view.animationFrame !== null) cancelAnimationFrame(view.animationFrame);
    view.active = false; state.timelineView = null;
    $(".inference-grid").classList.toggle("timeline-layout", isTimelineInput());
  }
  function svgElement(tag, attributes = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
    return node;
  }
  function pointIndexAtTime(points, timestamp) {
    let lo = 0, hi = points.length;
    while (lo < hi) { const middle = (lo + hi) >> 1; if (points[middle].timestamp <= timestamp + 0.00001) lo = middle + 1; else hi = middle; }
    return lo - 1;
  }
  function timelineDuration(view) {
    return view.job.result.timeline.duration_seconds || (Number.isFinite(view.video.duration) ? view.video.duration : 0) || 1;
  }
  function seekTimeline(view, timestamp) {
    if (!Number.isFinite(timestamp)) return;
    view.video.pause();
    const target = Math.max(0, Math.min(timestamp, timelineDuration(view)));
    view.video.currentTime = target;
    updateTimelinePlayback(view, target);
  }
  function stepTimeline(view, direction) {
    const points = view.job.result.timeline.points;
    if (!points.length) return;
    const current = pointIndexAtTime(points, view.video.currentTime);
    const beyondAnalysis = view.job.status !== "complete" && view.video.currentTime > points[points.length - 1].timestamp + 0.00001;
    const index = Math.max(0, Math.min(points.length - 1, current + (direction < 0 && beyondAnalysis ? 0 : direction)));
    seekTimeline(view, points[index].timestamp + 0.000001);
  }
  function createTimeline(job) {
    disposeTimeline();
    const root = $("#inference-result"); root.replaceChildren(resultHeading("COMPLETION TIMELINE"));
    const body = el("div", "timeline-result"); root.append(body);
    const title = el("div", "timeline-title"); title.append(el("h3", "", "재생하며 작업 완료 시점 확인"), el("span", "timeline-sampling")); body.append(title);

    const analysis = el("div", "timeline-analysis");
    const analysisHeading = el("div", "timeline-analysis-heading");
    const analysisStatus = el("span", "", "영상 분석 중"); analysisStatus.id = "timeline-analysis-status";
    const analysisCount = el("strong", "", "0 / —"); analysisCount.id = "timeline-analysis-count";
    analysisHeading.append(analysisStatus, analysisCount);
    const analysisProgress = el("progress", "timeline-analysis-progress"); analysisProgress.id = "timeline-analysis-progress"; analysisProgress.max = 100; analysisProgress.value = 0; analysisProgress.setAttribute("aria-label", "영상 분석 진행률");
    const analysisDetail = el("p", "timeline-analysis-detail");
    analysis.append(analysisHeading, analysisProgress, analysisDetail); body.append(analysis);
    const connection = el("p", "timeline-connection"); connection.id = "poll-connection-message"; connection.hidden = true; body.append(connection);
    const error = el("p", "inline-error"); error.hidden = true; body.append(error);
    const errorDetails = el("details", "timeline-error-details"); errorDetails.hidden = true;
    const errorRaw = el("pre", ""); errorDetails.append(el("summary", "", "오류 상세 보기"), errorRaw); body.append(errorDetails);

    const videoStage = el("div", "timeline-video-stage");
    const video = el("video", "timeline-video"); video.id = "timeline-video"; video.src = job.result.video_url; video.controls = true; video.playsInline = true; video.preload = "auto"; video.setAttribute("aria-label", "작업 완료 확률과 동기화된 수행 영상");
    const videoError = el("p", "timeline-video-error", "영상을 재생하지 못했습니다. 잠시 후 페이지를 새로고침해주세요."); videoError.hidden = true;
    video.addEventListener("error", () => { videoError.hidden = false; }); videoStage.append(video, videoError); body.append(videoStage);

    const score = el("div", "timeline-score unknown"); score.id = "timeline-score";
    const scoreHeading = el("div", "timeline-score-heading"); scoreHeading.append(el("span", "", "이 시점까지 작업을 완료했을 확률"));
    const probability = el("strong", "", "—"); probability.id = "timeline-probability"; scoreHeading.append(probability);
    const meter = el("div", "timeline-probability-meter"); meter.id = "timeline-probability-bar"; meter.setAttribute("role", "progressbar"); meter.setAttribute("aria-label", "현재 시점의 작업 완료 확률"); meter.setAttribute("aria-valuemin", "0"); meter.setAttribute("aria-valuemax", "100");
    const fill = el("span", "timeline-probability-fill"); fill.id = "timeline-probability-fill";
    const marker = el("span", "timeline-threshold-marker"); meter.append(fill, marker);
    const scoreCaption = el("div", "timeline-score-caption");
    const decision = el("span", "", "아직 분석되지 않은 시점입니다"); decision.id = "timeline-decision";
    const scoreTime = el("span", "", ""); scoreTime.id = "timeline-score-time";
    scoreCaption.append(decision, scoreTime); score.append(scoreHeading, meter, scoreCaption); body.append(score);

    const playback = el("div", "timeline-playback-controls");
    const previous = button("← 이전", "button secondary small", () => stepTimeline(view, -1), "이전 평가 프레임으로 이동"); previous.id = "timeline-prev";
    const next = button("다음 →", "button secondary small", () => stepTimeline(view, 1), "다음 평가 프레임으로 이동"); next.id = "timeline-next";
    const playbackInfo = el("div", "timeline-playback-info");
    const currentTime = el("strong", "", "0.00초"); currentTime.id = "timeline-current-time";
    const currentFrame = el("span", "", ""); currentFrame.id = "timeline-current-frame";
    playbackInfo.append(currentTime, currentFrame); playback.append(previous, playbackInfo, next); body.append(playback);

    const chartBlock = el("div", "timeline-chart-block");
    const chartHeading = el("div", "timeline-chart-heading"); chartHeading.append(el("strong", "", "시간별 완료 확률"), el("span", "", "그래프를 눌러 장면으로 이동")); chartBlock.append(chartHeading);
    const chart = svgElement("svg", { viewBox: "0 0 640 190", id: "timeline-chart", class: "timeline-chart", role: "img", "aria-label": "시간에 따른 작업 완료 확률. 아래 탐색 막대로 장면을 이동할 수 있습니다." });
    const graph = svgElement("g"); chart.append(graph);
    const cursor = svgElement("line", { x1: 38, x2: 38, y1: 12, y2: 156, class: "timeline-playhead" });
    const dot = svgElement("circle", { r: 4, class: "timeline-current-dot" }); dot.style.display = "none"; chart.append(cursor, dot);
    const scrub = el("input", "timeline-scrub"); scrub.id = "timeline-scrub"; scrub.type = "range"; scrub.min = 0; scrub.max = timelineDuration({ job, video }); scrub.step = "any"; scrub.value = 0; scrub.setAttribute("aria-label", "영상 시점 탐색");
    scrub.addEventListener("input", () => seekTimeline(view, Number(scrub.value)));
    chart.addEventListener("click", event => {
      const bounds = chart.getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width * 640;
      seekTimeline(view, Math.max(0, Math.min(1, (x - 38) / 590)) * timelineDuration(view));
    });
    chartBlock.append(chart, scrub); body.append(chartBlock);

    const completion = el("div", "timeline-completion");
    const completionText = el("div", ""); completionText.append(el("span", "timeline-completion-label", "완료 추정 시점"));
    const completionTime = el("strong", "", "분석 중"); completionTime.id = "timeline-completion-time";
    const completionDetail = el("p", ""); completionText.append(completionTime, completionDetail);
    const jump = button("해당 장면으로 ↗", "button secondary small", () => seekTimeline(view, view.job.result.timeline.completion_time)); jump.id = "timeline-completion-jump"; jump.disabled = true;
    completion.append(completionText, jump); body.append(completion);
    const crossing = el("p", "timeline-crossing"); crossing.id = "timeline-first-crossing"; body.append(crossing);
    const notes = el("div", "timeline-notes");
    notes.append(el("p", "", "확률은 작업을 몇 % 수행했는지가 아닌, 현재까지 완료했을 가능성입니다. 각 시점까지의 장면만 사용하며 점수는 내려갈 수도 있습니다."));
    const early = el("p", "timeline-early-note", "처음 10프레임이 모이기 전에는 이미 본 프레임을 반복해 평가합니다."); notes.append(early); body.append(notes);
    const task = el("div", "task-block timeline-task"); task.append(el("div", "task-label", "TASK INSTRUCTION"), el("p", "task-text", job.task)); body.append(task);

    const view = { id: job.id, active: true, job, body, video, frameCallback: null, animationFrame: null, analysisStatus, analysisCount, analysisProgress, analysisDetail, connection, error, errorDetails, errorRaw, score, probability, meter, fill, marker, decision, scoreTime, currentTime, currentFrame, previous, next, chart, graph, cursor, dot, scrub, completion, completionTime, completionDetail, jump, crossing, early, displayedTime: 0, chartVersion: "" };
    const frameCallback = (_now, metadata) => {
      view.frameCallback = null;
      if (!view.active) return;
      updateTimelinePlayback(view, metadata.mediaTime);
      if (!video.paused && !video.ended) view.frameCallback = video.requestVideoFrameCallback(frameCallback);
    };
    const animationCallback = () => {
      view.animationFrame = null;
      if (!view.active) return;
      updateTimelinePlayback(view, video.currentTime);
      if (!video.paused && !video.ended) view.animationFrame = requestAnimationFrame(animationCallback);
    };
    const scheduleFrame = () => {
      if (video.requestVideoFrameCallback) { if (view.frameCallback === null) view.frameCallback = video.requestVideoFrameCallback(frameCallback); }
      else if (view.animationFrame === null) view.animationFrame = requestAnimationFrame(animationCallback);
    };
    video.addEventListener("play", scheduleFrame);
    video.addEventListener("loadeddata", () => { updateTimelinePlayback(view, video.currentTime); scheduleFrame(); });
    video.addEventListener("seeked", () => { updateTimelinePlayback(view, video.currentTime); scheduleFrame(); });
    video.addEventListener("timeupdate", () => { if (!video.requestVideoFrameCallback || video.paused || video.ended) updateTimelinePlayback(view, video.currentTime); });
    video.addEventListener("pause", () => updateTimelinePlayback(view, video.currentTime));
    state.timelineView = view; $(".inference-grid").classList.add("timeline-layout");
    return view;
  }
  function updateTimelinePlayback(view, timestamp) {
    if (!view.active || !Number.isFinite(timestamp)) return;
    view.displayedTime = timestamp;
    const timeline = view.job.result.timeline, points = timeline.points || [];
    const index = pointIndexAtTime(points, timestamp);
    const notYetAnalysed = view.job.status !== "complete" && (!points.length || timestamp > points[points.length - 1].timestamp + 0.00001);
    const point = !notYetAnalysed && index >= 0 ? points[index] : null;
    const valid = Boolean(point && validProbability(point.probability));
    const success = valid && point.probability >= timeline.threshold;
    view.score.className = `timeline-score${!valid ? " unknown" : success ? "" : " uncertain"}`;
    view.probability.textContent = valid ? `${percent(point.probability)}%` : "—";
    view.probability.dataset.probability = valid ? String(point.probability) : "";
    view.probability.dataset.frameIndex = valid ? String(point.frame_index) : "";
    view.probability.dataset.timestamp = valid ? String(point.timestamp) : "";
    view.fill.style.width = valid ? `${point.probability * 100}%` : "0%";
    if (valid) view.meter.setAttribute("aria-valuenow", String(point.probability * 100)); else view.meter.removeAttribute("aria-valuenow");
    view.meter.setAttribute("aria-valuetext", valid ? `${seconds(point.timestamp, 2)} 시점의 작업 완료 확률 ${percent(point.probability)}%` : "이 시점은 아직 분석되지 않았습니다");
    view.decision.textContent = !valid ? "아직 분석되지 않은 시점입니다" : success ? "완료 확률이 판정 기준 이상입니다" : "완료 확률이 판정 기준 미만입니다";
    view.scoreTime.textContent = valid ? `평가 시점 ${seconds(point.timestamp, 2)}` : "분석된 구간으로 이동해 확인하세요";
    view.currentTime.textContent = `${seconds(timestamp, 2)} / ${seconds(timelineDuration(view), 2)}`;
    view.currentFrame.textContent = valid ? `평가 프레임 ${point.frame_index + 1} / ${timeline.video_frame_count}` : "평가 대기 구간";
    view.previous.disabled = !points.length || (!notYetAnalysed && index <= 0);
    view.next.disabled = !points.length || index >= points.length - 1;
    if (document.activeElement !== view.scrub) view.scrub.value = timestamp;
    view.scrub.setAttribute("aria-valuetext", seconds(timestamp, 2));
    const x = 38 + Math.max(0, Math.min(1, timestamp / timelineDuration(view))) * 590;
    view.cursor.setAttribute("x1", x); view.cursor.setAttribute("x2", x);
    view.dot.style.display = valid ? "" : "none";
    if (valid) { view.dot.setAttribute("cx", 38 + point.timestamp / timelineDuration(view) * 590); view.dot.setAttribute("cy", 156 - point.probability * 144); }
    view.early.classList.toggle("highlight", Boolean(valid && point.frame_index < 9));
  }
  function drawTimelineChart(view) {
    const timeline = view.job.result.timeline, points = timeline.points || [], duration = timelineDuration(view);
    const version = `${points.length}:${duration}:${timeline.completion_time}:${view.job.status}`;
    if (view.chartVersion === version) return;
    view.chartVersion = version; view.graph.replaceChildren();
    for (const level of [0, .5, 1]) {
      const y = 156 - level * 144;
      view.graph.append(svgElement("line", { x1: 38, x2: 628, y1: y, y2: y, class: level === timeline.threshold ? "timeline-chart-threshold" : "timeline-chart-grid" }));
      const label = svgElement("text", { x: 31, y: y + 3, "text-anchor": "end", class: "timeline-chart-label" }); label.textContent = `${level * 100}%`; view.graph.append(label);
    }
    for (const fraction of [0, .25, .5, .75, 1]) {
      const label = svgElement("text", { x: 38 + fraction * 590, y: 178, "text-anchor": fraction === 0 ? "start" : fraction === 1 ? "end" : "middle", class: "timeline-chart-label" }); label.textContent = `${(duration * fraction).toFixed(1)}s`; view.graph.append(label);
    }
    if (points.length) {
      const last = points[points.length - 1], lastX = 38 + last.timestamp / duration * 590;
      if (view.job.status !== "complete") view.graph.append(svgElement("rect", { x: lastX, y: 12, width: Math.max(0, 628 - lastX), height: 144, class: "timeline-unanalysed-area" }));
      let path = `M ${38 + points[0].timestamp / duration * 590} ${156 - points[0].probability * 144}`;
      for (let index = 1; index < points.length; index++) {
        const x = 38 + points[index].timestamp / duration * 590;
        path += ` H ${x} V ${156 - points[index].probability * 144}`;
      }
      if (view.job.status === "complete") path += " H 628";
      view.graph.append(svgElement("path", { d: path, class: "timeline-chart-line" }));
    }
    if (Number.isFinite(timeline.completion_time)) {
      const x = 38 + timeline.completion_time / duration * 590;
      view.graph.append(svgElement("line", { x1: x, x2: x, y1: 12, y2: 156, class: "timeline-completion-marker" }));
      const label = svgElement("text", { x: Math.min(x + 5, 620), y: 24, "text-anchor": x > 550 ? "end" : "start", class: "timeline-completion-marker-label" }); label.textContent = "완료 추정"; view.graph.append(label);
    }
  }
  function renderTimeline(job, connectionMessage = "") {
    const view = state.timelineView?.id === job.id && state.timelineView.body.isConnected ? state.timelineView : createTimeline(job);
    view.job = job;
    const timeline = job.result.timeline, points = timeline.points || [], progress = job.progress || {};
    const completed = progress.completed ?? points.length, total = progress.total || 0;
    view.analysisStatus.textContent = job.status === "complete" ? "영상 분석 완료" : job.status === "error" ? "분석 중단 · 계산된 결과 보존" : "영상 분석 중 · 먼저 계산된 구간부터 확인하세요";
    view.analysisCount.textContent = `${completed} / ${total || "—"} 시점`;
    view.analysisProgress.value = total ? completed / total * 100 : 0;
    view.analysisDetail.textContent = `${points.length ? `${seconds(points[points.length - 1].timestamp, 2)}까지 분석됨` : "첫 평가 결과를 기다리고 있습니다"} · 누적 추론 ${seconds(job.result.inference_seconds, 1)}`;
    view.connection.textContent = connectionMessage; view.connection.hidden = !connectionMessage;
    const modelError = /500|Internal Server Error|127\.0\.0\.1:8000|ConnectionError|Connection refused|Max retries exceeded/i.test(job.error || "");
    view.error.textContent = job.status === "error" ? modelError ? "모델 서버 오류로 분석이 중단되었습니다. 계산된 구간은 계속 확인할 수 있습니다." : "분석이 중단되었습니다. 계산된 구간은 계속 확인할 수 있습니다. 오류 상세에서 원인을 확인해주세요." : "";
    view.error.hidden = job.status !== "error";
    view.errorDetails.hidden = job.status !== "error" || !job.error; view.errorRaw.textContent = job.error || "";
    $(".timeline-sampling", view.body).textContent = timeline.sampling === "frame" ? "매 프레임 평가" : "0.5초 간격 평가";
    view.marker.style.left = `${timeline.threshold * 100}%`;
    view.scrub.max = timelineDuration(view);
    const hasCompletion = Number.isFinite(timeline.completion_time);
    view.completion.classList.toggle("detected", hasCompletion);
    view.completionTime.textContent = hasCompletion ? seconds(timeline.completion_time, 2) : job.status === "complete" ? "완료 구간이 검출되지 않음" : "분석된 구간에서는 아직 없음";
    view.completionDetail.textContent = hasCompletion ? `${seconds(timeline.completion_confirmed_at, 2)}에 연속 조건 확인 · 확률 ${Math.round(timeline.threshold * 100)}% 이상이 ${timeline.hold_seconds}초간 이어진 첫 구간` : `연속 평가에서 완료 확률 ${Math.round(timeline.threshold * 100)}% 이상이 ${timeline.hold_seconds}초간 이어지면 표시합니다.`;
    view.jump.disabled = !hasCompletion;
    view.crossing.textContent = Number.isFinite(timeline.first_crossing_time) ? `처음 ${Math.round(timeline.threshold * 100)}% 이상으로 평가된 시점: ${seconds(timeline.first_crossing_time, 2)} · 완료 추정은 연속 조건으로 별도 확인합니다.` : `처음 ${Math.round(timeline.threshold * 100)}% 이상으로 평가된 시점: 아직 없음`;
    drawTimelineChart(view);
    updateTimelinePlayback(view, view.video.paused || view.video.seeking ? view.video.currentTime : view.displayedTime);
  }
  function renderJobResult(job, connectionMessage = "") {
    if (job.result?.kind === "timeline" && job.result.video_url) { renderTimeline(job, connectionMessage); return; }
    disposeTimeline();
    const root = $("#inference-result"); root.replaceChildren(resultHeading(job.source === "episode" ? "RE-RUN RESULT" : "LIVE RESULT"));
    if (job.status === "complete" && job.result) {
      const body = el("div", "job-result-content");
      body.append(scoreCard(job.result.probability, job.source === "episode" ? "새로 실행한 평가" : "모델 평가", 0.5));
      const task = el("div", "task-block"); task.append(el("div", "task-label", "TASK INSTRUCTION"), el("p", "task-text", job.task));
      const facts = el("div", "detail-facts"); facts.append(fact("추론 시간", seconds(job.result.inference_seconds, 2)), fact("입력 이미지", `${job.result.frames?.length || 0}장`));
      if (job.source === "episode") facts.append(fact("입력", episodeName(job.episode_index)));
      task.append(facts); body.append(task);
      if (job.result.video_url) { const video = el("video", "result-video"); video.src = job.result.video_url; video.controls = true; video.playsInline = true; video.preload = "metadata"; video.setAttribute("aria-label", "추론에 사용된 수행 영상"); body.append(video); }
      body.append(framesView(job.result.frames || [])); root.append(body); return;
    }
    const body = el("div", `job-state${job.status === "error" ? " error" : ""}`);
    const header = el("div", "job-state-header"); if (ACTIVE.has(job.status)) header.append(el("span", "spinner"));
    header.append(el("strong", "", STATUS[job.status] || "상태 확인 중")); body.append(header);
    body.append(el("p", "", job.status === "error" ? job.error || jobMessage(job) || "추론 중 오류가 발생했습니다." : jobMessage(job) || "서버에서 입력을 처리하고 있습니다."));
    if (ACTIVE.has(job.status)) {
      const steps = el("div", "job-steps"); const phases = ["queued", "preparing", "inferencing"]; const current = phases.indexOf(job.status);
      phases.forEach((phase, index) => steps.append(el("div", `job-step${index === current ? " current" : index < current ? " done" : ""}`, `${String(index + 1).padStart(2, "0")} ${STATUS[phase]}`))); body.append(steps);
      const connection = el("p", "", connectionMessage); connection.id = "poll-connection-message"; connection.hidden = !connectionMessage; body.append(connection);
    }
    const footer = el("div", "job-state-footer"); footer.append(el("span", "", job.source === "episode" ? episodeName(job.episode_index) : "새 데이터"), el("span", "", jobTime(job.created_at))); body.append(footer);
    if (job.status === "error") {
      body.append(el("p", "", job.source === "episode" ? "평가 결과 화면에서 같은 입력으로 다시 추론할 수 있습니다." : "이 화면에서 선택한 입력은 유지됩니다. 입력을 확인한 뒤 다시 시도해주세요."));
      if (job.source === "episode") body.append(button("에피소드로 이동", "button secondary small", () => { const episode = state.evaluation?.episodes.find(item => item.episode_index === job.episode_index); if (episode) { state.selectedEpisode = episode; renderEpisodes(); renderEpisode(); setTab("evaluation", true); } }));
    }
    const task = el("div", "task-block"); task.append(el("div", "task-label", "TASK INSTRUCTION"), el("p", "task-text", job.task)); body.append(task); root.append(body);
  }
  function renderRerun() {
    const root = $("#rerun-output"); if (!root || !state.selectedEpisode) return;
    const job = state.episodeJobs.get(state.selectedEpisode.episode_index); if (!job) return;
    root.hidden = false; root.replaceChildren();
    if (job.status === "complete" && job.result) {
      const success = job.result.probability >= 0.5;
      const result = el("div", `rerun-complete${success ? "" : " uncertain"}`);
      const text = el("div", ""); text.append(el("p", "", "새로 실행한 결과 · 저장된 평가와 별도"), el("small", "", `${success ? "작업 완료 추정" : "작업 미완료 추정"} · 추론 ${seconds(job.result.inference_seconds, 2)}`)); result.append(text, el("strong", "", `${percent(job.result.probability)}%`)); root.append(result);
    } else if (job.status === "error") root.append(el("p", "inline-error", job.error || jobMessage(job) || "추론 중 오류가 발생했습니다. 다시 시도해주세요."));
    else { const status = el("div", "job-pending-inline"); status.append(el("span", "spinner"), el("span", "", `${STATUS[job.status] || job.status}${job.message ? ` · ${jobMessage(job)}` : ""}`)); root.append(status); }
  }

  for (const tab of $$("[data-tab]")) {
    tab.addEventListener("click", () => setTab(tab.dataset.tab));
    tab.addEventListener("keydown", event => { if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) { event.preventDefault(); const next = event.key === "Home" ? "evaluation" : event.key === "End" ? "inference" : tab.dataset.tab === "evaluation" ? "inference" : "evaluation"; setTab(next, true); } });
  }
  $("#reload-evaluation").addEventListener("click", loadEvaluation);
  $("#mode-video").addEventListener("click", () => setMode("video"));
  $("#mode-frames").addEventListener("click", () => setMode("frames"));
  $("#analysis-mode").addEventListener("change", event => { state.analysis = event.target.value; syncAnalysisControls(); setFormError(); });
  $("#choose-main").addEventListener("click", () => $("#main-file-input").click());
  $("#main-file-input").addEventListener("change", event => { addMainFiles([...event.target.files]); event.target.value = ""; });
  for (const side of ["left", "right"]) {
    $(`#choose-${side}`).addEventListener("click", () => $(`#${side}-file-input`).click());
    $(`#${side}-file-input`).addEventListener("change", event => { addAuxiliary(side, event.target.files[0]); event.target.value = ""; });
  }
  const dropzone = $("#main-dropzone");
  let dragDepth = 0;
  dropzone.addEventListener("dragenter", event => { event.preventDefault(); if (!state.pending) { dragDepth++; dropzone.classList.add("dragover"); } });
  dropzone.addEventListener("dragover", event => { event.preventDefault(); event.dataTransfer.dropEffect = state.pending ? "none" : "copy"; });
  dropzone.addEventListener("dragleave", event => { event.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) dropzone.classList.remove("dragover"); });
  dropzone.addEventListener("drop", event => { event.preventDefault(); dragDepth = 0; dropzone.classList.remove("dragover"); addMainFiles([...event.dataTransfer.files]); });
  document.addEventListener("dragover", event => { if (event.dataTransfer?.types.includes("Files")) event.preventDefault(); });
  document.addEventListener("drop", event => { if (event.dataTransfer?.types.includes("Files")) event.preventDefault(); });
  $("#inference-form").addEventListener("submit", submitInference);
  $("#refresh-jobs").addEventListener("click", loadJobs);
  $("#close-frame-dialog").addEventListener("click", () => $("#frame-dialog").close());
  $("#frame-dialog").addEventListener("click", event => { if (event.target === event.currentTarget) { const rect = event.currentTarget.getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) event.currentTarget.close(); } });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { loadHealth(); if (state.activeJob) schedulePoll(0); } });
  window.addEventListener("pagehide", event => { if (!event.persisted) for (const url of state.objectUrls.values()) URL.revokeObjectURL(url); });
  syncAnalysisControls(); updateActionAvailability(); loadHealth(); loadEvaluation(); loadJobs();
  setInterval(loadHealth, 20000);
})();
