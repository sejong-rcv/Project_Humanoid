"""Keep remote ACT's transport while separating pause, first pose, and inference."""

import time


def guarded_reset_class(base):
    """Build the process-local reset adapter without opening any hardware IO."""
    class GuardedReset(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pause_only = False
            self.resume_from_hold = False

        def key(self, key, pressed_at, now):
            if key == "space":
                # The upstream runner issues this internally at initial arrival.
                # Only the overlay's explicit UI request ('r') may resume ACT.
                return False
            if key == "r":
                if pressed_at < self.entered_at:
                    return False
                if self.phase == "paused":
                    self.resume_from_hold = True
                    self.transition("restore_gains", now)
                    return False
                if self.phase == "waiting":
                    self.resume_from_hold = False
                    return super().key("space", pressed_at, now)
                return False
            if key == "i" and self.phase == "paused" and pressed_at >= self.entered_at:
                self.pause_only = False
                self.resume_from_hold = False
                self.transition("ready_gains", now)
                return False
            if key == "p" and self.phase == "policy":
                self.target.pending = None
                self.curve = self.target.curve
                self.pause_only = True
                self.resume_from_hold = False
                self.transition("braking", now)
                return True  # Upstream invalidates the in-flight inference generation.
            return False

        def sample(self, now, measured):
            if self.phase == "braking" and self.pause_only:
                self.q = self.curve.sample(now)
                if now >= self.curve.start_s + 2 * self.curve.duration_s:
                    self.transition("paused", now)
            elif self.phase == "paused":
                pass
            elif self.phase == "restore_gains" and self.resume_from_hold:
                # Pause retained these gains. Keep them unchanged until the
                # runner replaces its target and admits a fresh even generation.
                if now - self.entered_at >= 0.5:
                    self.transition("resuming", now)
            else:
                return super().sample(now, measured)
            self.target._positions(self.q)
            self.target.check_tracking(measured, self.q)
            return self.q.copy(), self.kp.copy(), self.kd.copy()

    return GuardedReset


def guarded_web_class(base):
    """Build web controls that preload models but never automatically start motion."""
    class GuardedWeb(base):
        def __init__(self, *args, **kwargs):
            self.preload_requested = False
            self.requested_start_mode = "inference"
            self.prepare_policy_switch = None
            self.policy_switch_pending = None
            self.switch_needs_first_pose = False
            self._switch_first_pose_requested = False
            super().__init__(*args, **kwargs)

        def update(self, phase, **values):
            if phase == "waiting":
                with self.lock:
                    if self.switch_needs_first_pose and self._switch_first_pose_requested:
                        self.switch_needs_first_pose = False
                        self._switch_first_pose_requested = False
            super().update(phase, **values)
            if phase == "idle" and not self.preload_requested:
                self.preload_requested = True
                for key, policy in self.policies.items():
                    if policy["status"] == "unloaded" and policy.get("preload", True):
                        self.manage_model("load", key)

        def actions(self):
            if self.shutdown_requested.is_set():
                return []
            if self.pending == "switch_policy":
                return ["stop", "shutdown"]
            if self.state["phase"] == "paused":
                choices = (["move_first"] if self.switch_needs_first_pose else ["resume", "move_first"])
                if self.pending is not None:
                    choices = []
                return choices + ["stop", "shutdown"]
            actions = super().actions()
            if self.switch_needs_first_pose:
                actions = [action for action in actions if action != "resume"]
            if "start" in actions:
                return ["move_first", *actions]
            return actions

        def _switch_supported(self):
            names = ("pick_60", "place_60", "pick_200", "place_200")
            return [name for name in names if name in self.policies]

        def _can_switch(self):
            return (
                self.started.is_set()
                and not self.stopped.is_set()
                and not self.shutdown_requested.is_set()
                and self.state["phase"] in ("paused", "waiting")
                and self.pending is None
                and self.policy_switch_pending is None
                and self.state["policy_id"] in self._switch_supported()
                and callable(self.prepare_policy_switch)
            )

        def _can_select(self):
            return super()._can_select() or self._can_switch()

        def model_actions(self, policy):
            if self.started.is_set():
                return []
            return super().model_actions(policy)

        def select_policy(self, policy_id):
            if not self.started.is_set():
                return super().select_policy(policy_id)
            with self.lock:
                if not isinstance(policy_id, str) or policy_id not in self.policies:
                    raise ValueError("unknown policy")
                if not self._can_switch():
                    raise RuntimeError("파지 자세 유지 상태에서 정책을 변경할 수 있습니다.")
                if policy_id not in self._switch_supported():
                    raise RuntimeError("유지 중 모델 전환은 Pick/Place 60·200 모델에서 지원합니다.")
                if policy_id == self.state["policy_id"]:
                    return
                if self.policies[policy_id]["status"] != "ready":
                    raise RuntimeError("GPU 로딩이 완료된 정책만 선택할 수 있습니다.")
                self.pending = "switch_policy"
                self.policy_switch_pending = policy_id
                self.state["error"] = None
                prepare = self.prepare_policy_switch
            try:
                prepare(policy_id)
            except Exception as error:
                self.complete_policy_switch(policy_id, error=f"{type(error).__name__}: {error}")
                raise

        def complete_policy_switch(self, policy_id, error=None):
            with self.lock:
                if (
                    self.policy_switch_pending != policy_id
                    or self.pending != "switch_policy"
                    or not self.started.is_set()
                    or self.stopped.is_set()
                    or self.shutdown_requested.is_set()
                    or self.state["phase"] not in ("paused", "waiting")
                ):
                    return False
                if error is None:
                    old = self.policies[self.state["policy_id"]]
                    if old["status"] == "active":
                        old["status"] = "ready"
                    policy = self.policies[policy_id]
                    policy["status"] = "active"
                    self.state.update(
                        policy_id=policy_id,
                        checkpoint=policy["checkpoint"],
                        pose_file=policy["pose_file"],
                        pose_name=policy["pose_name"],
                        waist_yaw_step_gate=policy.get("waist_yaw_step_gate", True),
                        server_pid=policy.get("pid"),
                        phase="paused",
                        policy_seq=None,
                        error=None,
                    )
                    self.switch_needs_first_pose = True
                    self._switch_first_pose_requested = False
                    self.observation = None
                    self.state.pop("sender_diagnostics", None)
                    self.corrections.clear()
                else:
                    self.state["error"] = str(error)
                self.pending = None
                self.policy_switch_pending = None
                return True

        def finish_run(self, result):
            with self.lock:
                self.prepare_policy_switch = None
                self.policy_switch_pending = None
                self.switch_needs_first_pose = False
                self._switch_first_pose_requested = False
            return super().finish_run(result)

        def _launch(self, mode):
            self.requested_start_mode = mode
            self.switch_needs_first_pose = False
            self._switch_first_pose_requested = False
            self.stopped.clear()
            self._clear_preview()
            self.state.update(
                error=None, preview_error=None, dds_writes=0,
                hardware_executed=False, command_count=0, policy_seq=None,
                phase="starting", launch_mode=mode,
            )
            self.started.set()

        def command(self, action):
            if action in ("move_first", "resume", "start"):
                with self.lock:
                    if action not in self.actions():
                        raise RuntimeError("현재 상태에서 실행할 수 없는 명령입니다.")
                    if action == "move_first":
                        if self.state["phase"] == "paused":
                            self._switch_first_pose_requested = self.switch_needs_first_pose
                            self.keys.put(("i", time.monotonic()))
                        else:
                            self._launch("first_frame")
                    elif action == "resume":
                        self.keys.put(("r", time.monotonic()))
                    else:
                        self._launch("inference")
                    self.pending = action
                return
            return super().command(action)

        def snapshot(self):
            result = super().snapshot()
            result.update(
                pause_behavior="bounded_brake_then_hold_current_pose",
                init_pose_auto_resume=False,
                first_pose_feature=next((p.get("first_frame", {}).get("feature")
                                         for p in result.get("policies", [])
                                         if p["id"] == result.get("policy_id")), None),
                launch_mode=self.requested_start_mode,
                switch_supported=self._switch_supported() if self.started.is_set() else None,
                policy_switch_pending=self.policy_switch_pending,
                switch_needs_first_pose=self.switch_needs_first_pose,
            )
            return result

    return GuardedWeb


def overlay_page(page):
    """Patch only this launcher's existing HTML, failing on incompatible markup."""
    replacements = {
        '필요한 체크포인트만 GPU에 올리세요. 모델 로딩만으로 로봇이 움직이지 않습니다.':
            '자동 로드로 설정된 모델을 시작 시 GPU에 올립니다. 모델 로딩과 선택만으로 로봇이 움직이지 않습니다.',
        '<button data-action="start" disabled>Init Pose 이동 후 추론 시작</button>':
            '<button data-action="move_first" disabled>학습 첫 프레임 action 자세로 이동</button>'
            '<button data-action="start" disabled>현재 자세에서 추론 시작</button>',
        '<button data-action="pause" disabled>일시정지 → Init Pose</button>':
            '<button data-action="pause" disabled>추론 정지 · 파지 자세 유지</button>',
        '<button data-action="stop" disabled>추론 종료</button>':
            '<button data-action="stop" disabled>제어 종료 (송신 중단)</button>',
        '<button data-action="resume" disabled>추론 재개</button>':
            '<button data-action="resume" disabled>새 관측으로 추론 시작 · 재개</button>',
        "waiting:'Init Pose 유지 · 재개 대기'":
            "waiting:'학습 첫 프레임 도착 · 추론 시작 대기',paused:'감속 완료 · 현재 자세 유지'",
        '<dt>복귀 자세</dt>': '<dt>학습 첫 프레임 자세</dt>',
        '<dd id="pose">—</dd>':
            '<dd id="pose">—</dd><dt>첫 프레임 출처 · Yaw</dt><dd id="first-frame">—</dd>',
        "put('pose',s.pose_name);":
            "put('pose',s.pose_name);const first=(s.policies||[]).find(p=>p.id===s.policy_id)?.first_frame;"
            "put('first-frame',first&&first.feature?'학습 ep '+first.episode_index+' / frame '+first.frame_index+"
            "' · 원본 ep '+(first.source_episode_index??'—')+' / frame '+(first.source_frame_index??'—')+"
            "' · 이동 기준 '+first.feature+' · 관측 yaw '+(Number.isFinite(first.observation_yaw_rad)?first.observation_yaw_rad.toFixed(6):'—')+' rad'+"
            "' · action 목표 yaw '+(Number.isFinite(first.recorded_action_yaw_rad)?first.recorded_action_yaw_rad.toFixed(6):'—')+' rad':'—');",
        '<p class="sub" id="hint"></p>':
            '<p class="sub" id="hint"></p><p class="sub">첫 자세는 선택 모델 학습 데이터의 '
            '첫 프레임 action(기록된 관절 명령)입니다. 도착 후 추론 시작을 따로 누릅니다. '
            'Pick 완료 → 추론 정지 · 파지 자세 유지 → Place 선택 → 첫 action 자세 이동 → 추론 재개. '
            '모델 선택 중에도 현재 명령을 유지합니다. 제어 종료는 송신을 중단합니다.</p>',
        "const available=policies.filter(p=>['ready','active'].includes(p.status)),nextOptions=JSON.stringify(available.map(p=>[p.id,p.name]));":
            "const available=policies.filter(p=>['ready','active'].includes(p.status)&&"
            "(!s.switch_supported||s.switch_supported.includes(p.id))),nextOptions=JSON.stringify(available.map(p=>[p.id,p.name]));",
    }
    for old, new in replacements.items():
        if page.count(old) != 1:
            raise RuntimeError(f"Incompatible remote web markup: expected one {old!r}")
        page = page.replace(old, new, 1)
    return page
