const state = {
  mode: "task",
  scenarios: [],
  payload: null,
  index: 0,
  timer: null,
  speed: 1,
};

const ids = [
  "monitor-mode-select", "scenario-select", "play-button", "pause-button",
  "step-button", "reset-button", "speed-select", "origin-badge",
  "transport-badge", "demo-badge", "validity-badge", "phase-value",
  "status-value", "reason-value", "uncertainty-value", "timeline",
  "evidence-list", "raw-sample", "position-value", "status-card",
  "error-message", "approach-panel", "left-tracking-value",
  "right-tracking-value", "left-errors-value", "right-errors-value",
  "torso-validity-value", "freshness-value", "skew-value",
  "ready-dwell-value", "settle-dwell-value", "vla-status-value",
  "stop-ticket-value", "transition-value",
  "stage-a-panel", "active-skill-value", "transition-evidence-value",
  "recovery-wait-value", "recovery-options-value", "adapter-kind-value",
  "actuation-authority-value",
];
const elements = Object.fromEntries(
  ids.map((id) => [id, document.getElementById(id)])
);

const endpoints = {
  task: {
    config: "/api/config",
    catalog: "/api/scenarios",
    scenarioPrefix: "/api/scenarios/",
  },
  approach: {
    config: "/api/approach/config",
    catalog: "/api/approach/scenarios",
    scenarioPrefix: "/api/approach/scenarios/",
  },
  "stage-a": {
    config: "/api/stage-a/config",
    catalog: "/api/stage-a/scenarios",
    scenarioPrefix: "/api/stage-a/scenarios/",
  },
};

function pause() {
  if (state.timer !== null) {
    window.clearInterval(state.timer);
    state.timer = null;
  }
}

function jsonText(value) {
  return value === null || value === undefined ? "—" : JSON.stringify(value, null, 2);
}

function dwellText(dwell, prefix) {
  if (!dwell) return "—";
  const elapsed = dwell[`${prefix}_elapsed_s`];
  const required = dwell[`${prefix}_required_s`];
  return elapsed === null || elapsed === undefined
    ? `— / ${required}s`
    : `${elapsed.toFixed(3)} / ${required}s`;
}

function renderApproach(sample, snapshot) {
  const isApproach = state.mode === "approach";
  elements["approach-panel"].hidden = !isApproach;
  if (!isApproach) return;

  const operands = snapshot.evidence?.[0]?.values ?? {};
  elements["left-tracking-value"].textContent = sample.left?.tracking_state ?? "MISSING";
  elements["right-tracking-value"].textContent = sample.right?.tracking_state ?? "MISSING";
  elements["left-errors-value"].textContent = jsonText(operands.visual_errors?.left);
  elements["right-errors-value"].textContent = jsonText(operands.visual_errors?.right);
  elements["torso-validity-value"].textContent = jsonText(operands.torso);
  elements["freshness-value"].textContent = jsonText(operands.ages_s);
  elements["skew-value"].textContent = operands.camera_skew_s === null || operands.camera_skew_s === undefined
    ? "—"
    : `${operands.camera_skew_s.toFixed(3)}s`;
  elements["ready-dwell-value"].textContent = dwellText(operands.dwell, "ready");
  elements["settle-dwell-value"].textContent = dwellText(operands.dwell, "settle");
  elements["vla-status-value"].textContent = operands.vla_status ?? sample.vla_status ?? "—";
  elements["stop-ticket-value"].textContent = jsonText(snapshot.stop_ticket);
  elements["transition-value"].textContent = snapshot.transition_allowed
    ? "ALLOWED"
    : "BLOCKED";
}

function renderStageA(snapshot) {
  const isStageA = state.mode === "stage-a";
  elements["stage-a-panel"].hidden = !isStageA;
  if (!isStageA) return;

  const transition = [...(snapshot.evidence ?? [])].reverse().find(
    (item) => item.rule === "step_transition" || item.rule === "recovery_decision"
  );
  elements["active-skill-value"].textContent = snapshot.active_skill ?? "—";
  elements["transition-evidence-value"].textContent = jsonText(transition ?? null);
  elements["recovery-wait-value"].textContent = snapshot.status === "RECOVERY_REQUIRED"
    ? "YES"
    : "NO";
  elements["recovery-options-value"].textContent = jsonText(snapshot.recovery_options);
  elements["adapter-kind-value"].textContent = state.payload.adapter?.kind ?? "—";
  elements["actuation-authority-value"].textContent =
    state.payload.adapter?.actuation_authority ?? "—";
}

function render() {
  if (!state.payload) return;
  const samples = state.payload.samples;
  const snapshots = state.payload.snapshots;
  const sample = samples[state.index];
  const snapshot = snapshots[state.index];

  elements["origin-badge"].textContent = `Origin ${state.payload.metadata.data_origin}`;
  elements["transport-badge"].textContent = `Transport ${state.payload.metadata.transport_kind}`;
  elements["demo-badge"].textContent = state.payload.config.demo_only ? "DEMO_ONLY" : "CONFIG";
  elements["validity-badge"].textContent = state.payload.validity_boundary ?? "TASK_TRACE_ONLY";
  elements["phase-value"].textContent = snapshot.phase;
  elements["status-value"].textContent = snapshot.status;
  elements["status-card"].dataset.status = snapshot.status;
  elements["reason-value"].textContent = snapshot.primary_reason ?? "—";
  elements["uncertainty-value"].textContent = snapshot.uncertain
    ? `YES · ${snapshot.uncertainty_reasons.join(", ")}`
    : "NO";
  elements["position-value"].textContent = `${state.index + 1} / ${samples.length} · t=${sample.t_s}s`;
  elements["raw-sample"].textContent = JSON.stringify(sample, null, 2);
  renderApproach(sample, snapshot);
  renderStageA(snapshot);

  elements.timeline.replaceChildren();
  snapshots.forEach((item, index) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", `Show sample ${index + 1}`);
    if (index === state.index) button.setAttribute("aria-current", "step");
    [`t=${item.t_s}s`, item.phase, item.status, item.primary_reason ?? "—"].forEach((value) => {
      const cell = document.createElement("span");
      cell.textContent = value;
      button.append(cell);
    });
    button.addEventListener("click", () => {
      pause();
      state.index = index;
      render();
    });
    row.append(button);
    elements.timeline.append(row);
  });

  elements["evidence-list"].replaceChildren();
  snapshot.evidence.forEach((item) => {
    const row = document.createElement("li");
    const rule = document.createElement("strong");
    const values = document.createElement("pre");
    rule.textContent = item.rule;
    values.textContent = JSON.stringify(item.values, null, 2);
    row.append(rule, values);
    elements["evidence-list"].append(row);
  });
}

function advance() {
  if (!state.payload) return;
  const finalIndex = state.payload.samples.length - 1;
  if (state.index >= finalIndex) {
    pause();
    return;
  }
  state.index += 1;
  render();
  if (state.index >= finalIndex) pause();
}

function play() {
  if (!state.payload || state.timer !== null) return;
  if (state.index >= state.payload.samples.length - 1) state.index = 0;
  render();
  state.timer = window.setInterval(advance, 500 / state.speed);
}

async function loadScenario(scenarioId) {
  pause();
  elements["error-message"].textContent = "";
  const prefix = endpoints[state.mode].scenarioPrefix;
  const response = await fetch(`${prefix}${encodeURIComponent(scenarioId)}`);
  if (!response.ok) throw new Error(`Scenario request failed (${response.status})`);
  state.payload = await response.json();
  state.index = 0;
  render();
}

async function loadMode(mode) {
  pause();
  state.mode = mode;
  state.payload = null;
  elements["error-message"].textContent = "";
  const route = endpoints[mode];
  const [configResponse, catalogResponse] = await Promise.all([
    fetch(route.config),
    fetch(route.catalog),
  ]);
  if (!configResponse.ok || !catalogResponse.ok) {
    throw new Error("Monitor configuration could not be loaded");
  }
  const config = await configResponse.json();
  const catalog = await catalogResponse.json();
  state.scenarios = catalog.scenarios;
  elements["scenario-select"].replaceChildren();
  state.scenarios.forEach((scenario) => {
    const option = document.createElement("option");
    option.value = scenario.id;
    option.textContent = scenario.id;
    elements["scenario-select"].append(option);
  });
  elements["scenario-select"].value = config.initial_scenario;
  await loadScenario(config.initial_scenario);
}

elements["play-button"].addEventListener("click", play);
elements["pause-button"].addEventListener("click", pause);
elements["step-button"].addEventListener("click", () => {
  pause();
  advance();
});
elements["reset-button"].addEventListener("click", () => {
  pause();
  state.index = 0;
  render();
});
elements["scenario-select"].addEventListener("change", async (event) => {
  try {
    await loadScenario(event.target.value);
  } catch (error) {
    elements["error-message"].textContent = error.message;
  }
});
elements["monitor-mode-select"].addEventListener("change", async (event) => {
  try {
    await loadMode(event.target.value);
  } catch (error) {
    elements["error-message"].textContent = error.message;
  }
});
elements["speed-select"].addEventListener("change", (event) => {
  const wasPlaying = state.timer !== null;
  pause();
  state.speed = Number(event.target.value);
  if (wasPlaying) play();
});

loadMode("task").catch((error) => {
  elements["error-message"].textContent = error.message;
});
