from importlib.resources import files


REQUIRED_IDS = (
    "monitor-mode-select",
    "scenario-select",
    "play-button",
    "pause-button",
    "step-button",
    "reset-button",
    "speed-select",
    "origin-badge",
    "transport-badge",
    "demo-badge",
    "phase-value",
    "status-value",
    "reason-value",
    "uncertainty-value",
    "timeline",
    "evidence-list",
    "raw-sample",
    "approach-panel",
    "left-tracking-value",
    "right-tracking-value",
    "left-errors-value",
    "right-errors-value",
    "torso-validity-value",
    "freshness-value",
    "skew-value",
    "ready-dwell-value",
    "settle-dwell-value",
    "vla-status-value",
    "stop-ticket-value",
    "transition-value",
    "validity-badge",
    "stage-a-panel",
    "active-skill-value",
    "transition-evidence-value",
    "recovery-wait-value",
    "recovery-options-value",
    "adapter-kind-value",
    "actuation-authority-value",
)


def test_dashboard_assets_and_required_dom_ids_exist() -> None:
    web = files("robot_agent_monitor").joinpath("web")
    html = web.joinpath("index.html").read_text(encoding="utf-8")
    js = web.joinpath("app.js").read_text(encoding="utf-8")
    css = web.joinpath("styles.css").read_text(encoding="utf-8")
    for element_id in REQUIRED_IDS:
        assert f'id="{element_id}"' in html
    assert "textContent" in js
    assert "innerHTML" not in js
    assert "fetch(" in js
    assert "/api/approach/scenarios" in js
    assert "/api/stage-a/scenarios" in js
    assert "transition_allowed" in js
    assert 'value="stage-a"' in html
    assert "active_skill" in js
    assert "recovery_options" in js
    assert ":root" in css
