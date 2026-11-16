const ACTION_CONFIRMATIONS = {
  init_pose: "로봇 PC에 저장된 pose를 불러와 Torque ON 후 실제 손을 움직일까요? 저장 파일이 없거나 잘못되었으면 동작하지 않습니다. 손 주변을 비워주세요.",
  free: "모든 모터의 Torque를 OFF할까요?",
  hold: "현재 자세를 P=1100 / 500mA normal hold로 고정할까요?",
  save_pose: "현재 encoder 위치를 기본 자세로 저장할까요?",
  save_pose_and_hold: "현재 자세를 저장하고 곧바로 Hold할까요?",
};

const state = { connected: false, busy: false, latest: null, pollTimer: null, dirtyTargets: new Map() };
const MANUAL_MCP_COMMAND_SIGNS = { left_mcp: 1, right_mcp: 1 };
const $ = (selector) => document.querySelector(selector);

function escapeHtml(value) {
  return String(value ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}

function formatNumber(value, digits = 0) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function formatCurrent(value) {
  return typeof value === "number" ? `${value}mA` : "—";
}

function jointLabel(name) {
  return name.replace(/^(left|right)_/, "").replaceAll("_", " ").toUpperCase();
}

function sideJoints(joints, side) {
  const order = [`${side}_mcp`, `${side}_thumb_cmc`, `${side}_thumb_ip`];
  return order.map((name) => [name, joints?.[name]]).filter(([, joint]) => joint);
}

function positionPercent(raw) {
  if (typeof raw !== "number" || !Number.isFinite(raw)) return 0;
  return Math.max(0, Math.min(100, (raw / 4095) * 100));
}

function signedAngle(degrees) {
  return ((degrees + 180) % 360 + 360) % 360 - 180;
}

function unsignedAngle(degrees) {
  return ((degrees % 360) + 360) % 360;
}

function jointDegrees(name, raw) {
  if (typeof raw !== "number" || !Number.isFinite(raw)) return null;
  const countsPerRev = state.latest?.state?.counts_per_rev || 4096;
  const motorDegrees = raw * 360 / countsPerRev;
  const physicalDegrees = motorDegrees * (MANUAL_MCP_COMMAND_SIGNS[name] || 1);
  return name === "right_mcp" ? signedAngle(physicalDegrees) : unsignedAngle(physicalDegrees);
}

function jointBounds(name) {
  return name === "right_mcp"
    ? { min: -180, max: 179.9, maxExclusive: 180 }
    : { min: 0, max: 359.9, maxExclusive: 360 };
}

function renderJointRows(side, joints) {
  const entries = sideJoints(joints, side);
  if (!entries.length) return '<div class="empty-state">연결하면 모터 상태가 표시됩니다.</div>';
  return entries.map(([name, joint]) => {
    const present = joint.present_position;
    const degrees = jointDegrees(name, present);
    const bounds = jointBounds(name);
    const errors = Array.isArray(joint.hardware_error_flags) ? joint.hardware_error_flags.join(", ") : "";
    const torqueClass = joint.torque_enabled ? "on" : "off";
    const target = state.dirtyTargets.has(name) ? state.dirtyTargets.get(name) : (degrees ?? 0);
    return `<div class="joint-row" data-joint="${escapeHtml(name)}"><div class="joint-name">${escapeHtml(jointLabel(name))}<small>ID ${escapeHtml(joint.id)}</small></div><div class="joint-control"><div class="position-track" title="${escapeHtml(formatNumber(present))} raw"><div class="position-fill" style="width:${positionPercent(present)}%"></div></div><div class="target-line"><span class="target-label">TARGET</span><input class="target-range" data-joint="${escapeHtml(name)}" type="range" min="${bounds.min}" max="${bounds.max}" step="0.1" value="${escapeHtml(target)}" aria-label="${escapeHtml(name)} target angle" /><input class="target-number" data-joint="${escapeHtml(name)}" type="number" min="${bounds.min}" max="${bounds.max}" step="0.1" value="${escapeHtml(target)}" aria-label="${escapeHtml(name)} target angle in degrees" /></div></div><div class="position-values"><strong class="present-degrees">${escapeHtml(formatNumber(degrees, 1))}°</strong><small><span class="present-raw">${escapeHtml(formatNumber(present))}</span> raw · <span class="torque-${torqueClass} torque-state">${escapeHtml(joint.torque_enabled ? "ON" : "OFF")}</span>${errors ? ` · ${escapeHtml(errors)}` : ""}</small><button class="mini-apply" data-apply-joint="${escapeHtml(name)}" type="button">적용</button></div></div>`;
  }).join("");
}

function renderHand(side, joints) {
  const entries = sideJoints(joints, side);
  const root = $(`#${side}Joints`);
  const expected = entries.map(([name]) => name).join(",");
  const existing = [...root.querySelectorAll(".joint-row")].map((row) => row.dataset.joint).join(",");
  if (expected !== existing) root.innerHTML = renderJointRows(side, joints);
  entries.forEach(([name, joint]) => {
    const row = root.querySelector(`[data-joint="${name}"]`);
    if (!row) return;
    const present = joint.present_position;
    const degrees = jointDegrees(name, present);
    row.querySelector(".position-fill").style.width = `${positionPercent(present)}%`;
    row.querySelector(".present-degrees").textContent = `${formatNumber(degrees, 1)}°`;
    row.querySelector(".present-raw").textContent = formatNumber(present);
    const torqueState = row.querySelector(".torque-state");
    torqueState.textContent = joint.torque_enabled ? "ON" : "OFF";
    torqueState.className = `torque-${joint.torque_enabled ? "on" : "off"} torque-state`;
    if (!state.dirtyTargets.has(name) && degrees !== null) {
      row.querySelector(".target-range").value = degrees;
      row.querySelector(".target-number").value = degrees.toFixed(1);
    }
    row.querySelector(".mini-apply").disabled = state.busy || !state.connected;
  });
  const torqueOn = entries.filter(([, joint]) => joint.torque_enabled).length;
  const currentValues = entries.map(([, joint]) => joint.present_current_mA).filter((value) => typeof value === "number");
  const current = currentValues.length ? currentValues.reduce((sum, value) => sum + Math.abs(value), 0) / currentValues.length : null;
  const faults = entries.filter(([, joint]) => joint.hardware_error_status).length;
  $(`#${side}TorqueSummary`).textContent = `Torque ${torqueOn}/${entries.length || 3} ON`;
  $(`#${side}CurrentSummary`).textContent = `Avg ${formatCurrent(current === null ? null : Math.round(current))}`;
  $(`#${side}SideState`).textContent = faults ? "FAULT" : torqueOn ? "ACTIVE" : "TORQUE OFF";
  $(`#${side}SideState`).classList.toggle("fault", Boolean(faults));
}

function profileText(joints) {
  const profiles = Object.values(joints || {}).map((joint) => {
    const values = [joint.position_p_gain, joint.current_limit_mA, joint.goal_current_mA];
    return values.every((value) => typeof value === "number") ? values.join("/") : null;
  }).filter(Boolean);
  const unique = [...new Set(profiles)];
  if (!unique.length) return "—";
  if (unique.length === 1) {
    const [p, limit] = unique[0].split("/");
    return `P${p} · ${limit}mA`;
  }
  return "MIXED";
}

function render(snapshot) {
  state.latest = snapshot;
  state.connected = Boolean(snapshot.connected);
  state.busy = Boolean(snapshot.busy);
  const pill = $("#statusPill");
  pill.classList.toggle("connected", state.connected && !state.busy);
  pill.classList.toggle("busy", state.busy);
  pill.classList.toggle("error", Boolean(snapshot.last_error));
  $("#statusText").textContent = state.busy ? "작업 중" : state.connected ? "연결됨" : "연결 대기";
  $("#connectionStat").textContent = state.connected ? (state.busy ? "BUSY" : "ONLINE") : "OFFLINE";
  $("#hostStat").textContent = snapshot.host || "—";
  $("#profileStat").textContent = profileText(snapshot.state?.joints);
  const actionNames = { init_pose: "INIT DEFAULT POSE", free: "TORQUE OFF", hold: "HOLD", pose: "TARGET APPLY", save_pose: "SAVE POSE", save_pose_and_hold: "SAVE + HOLD" };
  $("#lastAction").textContent = snapshot.last_action ? (actionNames[snapshot.last_action] || snapshot.last_action.toUpperCase()) : "READY";
  $("#connectionMeta").textContent = snapshot.socket || "loopback only";
  $("#connectButton").disabled = state.busy;
  $("#disconnectButton").disabled = state.busy || !state.connected;
  document.querySelectorAll("[data-action], [data-apply-all]").forEach((button) => { button.disabled = state.busy || !state.connected; });

  const joints = snapshot.state?.joints || {};
  renderHand("left", joints);
  renderHand("right", joints);
  const allJoints = Object.values(joints);
  const torqueOn = allJoints.filter((joint) => joint.torque_enabled).length;
  const faults = snapshot.state?.hardware_error_ids || allJoints.filter((joint) => joint.hardware_error_status).map((joint) => joint.id);
  $("#torqueStat").textContent = state.connected ? `${torqueOn} / ${allJoints.length || 6}` : "—";
  $("#faultStat").textContent = faults.length ? `${faults.length} ERROR` : state.connected ? "CLEAR" : "—";
  $("#faultStat").classList.toggle("fault-text", Boolean(faults.length));
}

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json", ...(options.headers || {}) }, ...options });
  const data = await response.json().catch(() => ({ ok: false, error: { message: "invalid server response" } }));
  if (!response.ok || data.ok === false) {
    const error = data.error || {};
    throw new Error(`${error.type || "RequestError"}: ${error.message || response.statusText}`);
  }
  return data;
}

function toast(message, kind = "success") {
  const node = document.createElement("div");
  node.className = `toast ${kind}`;
  node.textContent = message;
  $("#toastStack").appendChild(node);
  window.setTimeout(() => node.remove(), 3600);
}

async function refresh({ silent = false } = {}) {
  try {
    render(await api("/api/state"));
  } catch (error) {
    $("#statusText").textContent = "서버 오류";
    $("#statusPill").classList.add("error");
    if (!silent) toast(error.message, "error");
  }
}

async function connect(event) {
  event?.preventDefault();
  const host = $("#hostInput").value.trim();
  const socket = $("#socketInput").value.trim();
  if (!host || !socket) { toast("연결 대상과 socket을 입력하세요.", "error"); return; }
  $("#connectButton").disabled = true;
  $("#statusText").textContent = "연결 중";
  try {
    const result = await api("/api/connect", { method: "POST", body: JSON.stringify({ host, socket }) });
    state.dirtyTargets.clear();
    render(result);
    toast("Robot PC에 연결했습니다.");
  } catch (error) {
    toast(error.message, "error");
    await refresh({ silent: true });
  }
}

async function disconnect() {
  try {
    state.dirtyTargets.clear();
    render(await api("/api/disconnect", { method: "POST", body: "{}" }));
    toast("연결을 해제했습니다.");
  } catch (error) { toast(error.message, "error"); }
}

function findSavedPath(value) {
  if (!value || typeof value !== "object") return null;
  if (typeof value.path === "string") return value.path;
  for (const nested of Object.values(value)) { const result = findSavedPath(nested); if (result) return result; }
  return null;
}

async function runAction(action) {
  if (state.busy || !state.connected) return;
  if (ACTION_CONFIRMATIONS[action] && !window.confirm(ACTION_CONFIRMATIONS[action])) return;
  render({ ...(state.latest || {}), connected: true, busy: true, state: state.latest?.state || null });
  try {
    const result = await api("/api/action", { method: "POST", body: JSON.stringify({ action }) });
    const savedPath = findSavedPath(result.result);
    if (savedPath) $("#posePath").textContent = `기본 자세: ${savedPath}`;
    if (action === "init_pose" || action === "free" || action === "hold" || action === "save_pose_and_hold") state.dirtyTargets.clear();
    render(result.snapshot);
    toast(`${result.label || action} 완료`);
    await refresh({ silent: true });
  } catch (error) {
    toast(error.message, "error");
    await refresh({ silent: true });
  }
}

function collectPose(names = null) {
  const selected = names || [...document.querySelectorAll(".target-number")].map((input) => input.dataset.joint);
  const pose = {};
  for (const name of selected) {
    const input = document.querySelector(`.target-number[data-joint="${name}"]`);
    const value = Number(input?.value);
    const bounds = jointBounds(name);
    if (!Number.isFinite(value) || value < bounds.min || value >= bounds.maxExclusive) {
      throw new Error(`${name}: target angle must be in [${bounds.min}, ${bounds.maxExclusive})`);
    }
    pose[name] = value;
  }
  return pose;
}

async function runPose(pose) {
  if (state.busy || !state.connected) return;
  render({ ...(state.latest || {}), connected: true, busy: true, state: state.latest?.state || null });
  try {
    const result = await api("/api/pose", { method: "POST", body: JSON.stringify({ pose }) });
    Object.keys(pose).forEach((name) => state.dirtyTargets.delete(name));
    render(result.snapshot);
    toast("Target position을 적용했습니다.");
    await refresh({ silent: true });
  } catch (error) {
    toast(error.message, "error");
    await refresh({ silent: true });
  }
}

function syncTargetInputs(input) {
  const name = input.dataset.joint;
  const value = Number(input.value);
  if (!Number.isFinite(value)) return;
  state.dirtyTargets.set(name, value);
  const row = input.closest(".joint-row");
  if (!row) return;
  const range = row.querySelector(".target-range");
  const number = row.querySelector(".target-number");
  if (input !== range) range.value = value;
  if (input !== number) number.value = value;
}

async function init() {
  try {
    const config = await api("/api/config");
    $("#hostInput").value = config.host || "";
    $("#socketInput").value = config.socket || "";
    $("#hostInput").readOnly = config.transport === "local";
    $("#hostLabel").textContent = config.transport === "local" ? "ROBOT PC (LOCAL)" : "SSH HOST";
    await connect();
  } catch (error) { toast(error.message, "error"); }
  state.pollTimer = window.setInterval(() => refresh({ silent: true }), 700);
}

$("#connectionForm").addEventListener("submit", connect);
$("#disconnectButton").addEventListener("click", disconnect);
$("#refreshButton").addEventListener("click", () => refresh());
document.querySelectorAll("[data-action]").forEach((button) => button.addEventListener("click", () => runAction(button.dataset.action)));
document.addEventListener("input", (event) => {
  if (event.target.matches(".target-range, .target-number")) syncTargetInputs(event.target);
});
document.addEventListener("click", (event) => {
  const jointButton = event.target.closest("[data-apply-joint]");
  if (jointButton) {
    try { runPose(collectPose([jointButton.dataset.applyJoint])); } catch (error) { toast(error.message, "error"); }
    return;
  }
  if (event.target.closest("[data-apply-all]")) {
    try { runPose(collectPose()); } catch (error) { toast(error.message, "error"); }
  }
});
init();
