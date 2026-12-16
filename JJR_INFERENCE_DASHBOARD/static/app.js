const $ = (selector) => document.querySelector(selector);

const jointMeta = [
  ["shoulder_pan", "베이스 회전"],
  ["shoulder_lift", "어깨"],
  ["elbow_flex", "팔꿈치"],
  ["wrist_flex", "손목 굽힘"],
  ["wrist_roll", "손목 회전"],
  ["gripper", "그리퍼"],
];

const modelLabels = {
  stopped: ["종료", ""],
  loading: ["로딩 중", "busy"],
  ready: ["준비", "ready"],
  stopping: ["종료 중", "busy"],
  error: ["오류", "danger"],
};

const runLabels = {
  idle: "평가 대기",
  preparing: "체크포인트 준비 중",
  starting: "장치 연결 중",
  running: "실제 모터 추론 중",
  stopping: "중지 처리 중",
  returning: "원위치 복귀 중",
  done: "평가 완료",
  stopped: "평가 중지",
  error: "평가 오류",
};

let toastTimer;
let videosLoadedAt = 0;
let lastErrorSignature = "";
let lastRecordingStatus = "idle";
let targets = [];
let targetsInitialized = false;

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function showToast(message, isError) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.className = "toast show" + (isError ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.className = "toast";
  }, 3600);
}

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "요청을 처리하지 못했습니다.");
  return payload;
}

async function post(path, body) {
  try {
    await request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    return true;
  } catch (error) {
    showToast(error.message, true);
    return false;
  }
}

function setStatus(element, text, tone) {
  element.textContent = text;
  element.className = "status-pill" + (tone ? " " + tone : "");
}

function formatValue(value, index) {
  if (!Number.isFinite(value)) return "—";
  return Number(value).toFixed(2) + (index === 5 ? "" : "°");
}

function renderJoints(current, predicted) {
  $("#jointRows").innerHTML = jointMeta.map((joint, index) => {
    const now = current ? current[index] : null;
    const next = predicted ? predicted[index] : null;
    return (
      '<div class="joint-row">' +
        '<div class="joint-name"><b>' + escapeHtml(joint[0]) + '</b><span>' + escapeHtml(joint[1]) + '</span></div>' +
        '<span class="joint-value current">' + formatValue(now, index) + '</span>' +
        '<span class="joint-value predicted">' + formatValue(next, index) + '</span>' +
      '</div>'
    );
  }).join("");
}

function renderLogs(logs) {
  const rows = (logs || []).slice(-18).reverse();
  $("#logRows").innerHTML = rows.length
    ? rows.map((log) => (
      '<div class="log-row ' + (log.source === "error" ? "error" : "") + '">' +
        '<time>' + escapeHtml(log.time) + '</time>' +
        '<b>' + escapeHtml(log.source.toUpperCase()) + '</b>' +
        '<span>' + escapeHtml(log.message) + '</span>' +
      '</div>'
    )).join("")
    : '<div class="empty">아직 기록이 없습니다.</div>';
}

function syncTargets(state, active) {
  if (!Array.isArray(state.targets) || !state.targets.length) return;
  targets = state.targets;
  const select = $("#targetObjectInput");
  const previous = select.value;
  if (!targetsInitialized) {
    select.innerHTML = targets.map((target) => (
      '<option value="' + escapeHtml(target.id) + '">' + escapeHtml(target.label) + '</option>'
    )).join("");
    targetsInitialized = true;
  }
  const desired = active ? state.inference.target_object : previous;
  if (targets.some((target) => target.id === desired)) select.value = desired;
  const selected = targets.find((target) => target.id === select.value);
  $("#taskInstruction").textContent = selected ? selected.instruction : "";
}

function renderStatus(state) {
  const model = state.model;
  const preview = state.preview;
  const recording = state.recording;
  const run = state.inference;
  const modelLabel = modelLabels[model.status] || [model.status, ""];
  setStatus($("#modelStatus"), modelLabel[0], modelLabel[1]);

  const active = ["preparing", "starting", "running", "stopping", "returning"].includes(run.status);
  syncTargets(state, active);
  $("#checkpointRun").textContent = state.run_name;
  $("#checkpointDetail").textContent = state.checkpoint_name + " · GR00T N1.5";
  $("#checkpointStep").textContent = Number(state.checkpoint_name.split("-").at(-1)).toLocaleString();
  const inferenceCameraActive = active && preview.front_ready && preview.wrist_ready;
  if (preview.status === "running" || inferenceCameraActive) {
    setStatus($("#cameraStatus"), "2대 연결", "ready");
  } else if (preview.status === "error") {
    setStatus($("#cameraStatus"), "오류", "danger");
  } else {
    setStatus($("#cameraStatus"), "전환 중", "busy");
  }

  const moving = ["running", "returning"].includes(run.status);
  if (run.status === "error") {
    setStatus($("#robotStatus"), "오류", "danger");
  } else if (run.status === "starting") {
    setStatus($("#robotStatus"), "연결 중", "busy");
  } else if (moving) {
    setStatus($("#robotStatus"), run.status === "returning" ? "복귀 중" : "모터 ON", "busy");
  } else {
    setStatus($("#robotStatus"), "토크 OFF", "ready");
  }

  $("#runState").textContent = runLabels[run.status] || run.status;
  $("#runTimer").textContent = run.elapsed.toFixed(1) + " / " + run.duration.toFixed(0) + "초";
  const progress = run.duration ? Math.min(100, (run.elapsed / run.duration) * 100) : 0;
  $("#progressBar").style.width = progress + "%";
  $("#inferenceLatency").textContent = run.last_inference_seconds == null
    ? "—"
    : Math.round(run.last_inference_seconds * 1000) + " ms";
  $("#chunkCount").textContent = String(run.chunks);
  $("#commandCount").textContent = String(run.commands);
  $("#homeState").textContent = run.start_state_warning
    ? "범위 밖 주의"
    : run.home_pose
      ? (run.status === "returning" ? "복귀 중" : "저장됨")
      : "미설정";
  $("#homeState").title = run.start_state_warning || "";

  const recordingActive = ["recording", "stopping"].includes(recording.status);
  $("#recordingState").textContent = recording.status === "recording"
    ? "녹화 중"
    : recording.status === "stopping"
      ? "녹화 종료 중"
      : recording.status === "error"
        ? "녹화 오류"
        : "수동 녹화 대기";
  const recordingSeconds = Math.floor(recording.elapsed || 0);
  $("#recordingTimer").textContent =
    String(Math.floor(recordingSeconds / 60)).padStart(2, "0") + ":" +
    String(recordingSeconds % 60).padStart(2, "0") + " · " +
    String(recording.frames || 0) + " frames";
  $("#recordingDot").className = "recording-dot" + (recordingActive ? " active" : "");
  const cameraFeedActive = preview.status === "running" || active;
  $("#startRecording").disabled = recordingActive || !cameraFeedActive || !preview.front_ready || !preview.wrist_ready;
  $("#stopRecording").disabled = !recordingActive;
  if (["recording", "stopping"].includes(lastRecordingStatus) && recording.status === "idle") {
    refreshVideos();
  }
  lastRecordingStatus = recording.status;

  $("#modelHint").textContent = model.error || (
    !state.checkpoint_ready
      ? state.checkpoint_name + "은 현재 학습 중입니다. 완료된 뒤 실행할 수 있습니다."
      : model.status === "ready"
        ? state.checkpoint_name + "이 GPU에 준비됐습니다. 원클릭 실행을 기다립니다."
        : model.status === "loading"
          ? state.checkpoint_name + " 가중치를 GPU에 올리는 중입니다."
          : "원클릭 추론을 누르면 모델 서버도 자동으로 준비합니다."
  );

  $("#startModel").disabled = !state.checkpoint_ready || model.status === "loading" || model.status === "ready" || active;
  $("#stopModel").disabled = model.status === "stopped" || model.status === "stopping" || active;
  $("#startInference").disabled = !state.checkpoint_ready || model.status === "stopping" || active;
  $("#stopHome").disabled = !["starting", "running"].includes(run.status);
  $("#emergencyStop").disabled = !active;
  $("#returnHome").disabled = active || !run.home_pose;
  $("#markSuccess").disabled = active || recordingActive || !run.latest_action_log;
  $("#markFailure").disabled = active || recordingActive || !run.latest_action_log;
  $("#durationInput").disabled = active;
  $("#horizonInput").disabled = active;
  $("#targetObjectInput").disabled = active;

  renderJoints(run.current_state, run.predicted_action);
  renderLogs(state.logs);
  const errorSignature = run.error || recording.error || preview.error || model.error || "";
  if (errorSignature && errorSignature !== lastErrorSignature) {
    showToast(errorSignature, true);
  }
  lastErrorSignature = errorSignature;
  if (preview.error) $("#modelHint").textContent = preview.error;
}

async function refreshStatus() {
  try {
    const state = await request("/api/status");
    renderStatus(state);
    if (Date.now() - videosLoadedAt > 5000) refreshVideos();
  } catch (error) {
    setStatus($("#modelStatus"), "연결 끊김", "danger");
  }
}

async function refreshVideos() {
  try {
    const payload = await request("/api/videos");
    videosLoadedAt = Date.now();
    $("#videoList").innerHTML = payload.videos.length
      ? payload.videos.map((video) => (
        '<button class="video-item" data-url="' + escapeHtml(video.url) + '" data-name="' + escapeHtml(video.name) + '">' +
          '<span class="video-icon">▶</span>' +
          '<span class="video-copy"><b>' + escapeHtml(video.name) + '</b>' +
          '<span>' + escapeHtml(video.modified) + " · " + video.size_mb + " MB</span></span>" +
        "</button>"
      )).join("")
      : '<div class="empty">수동으로 녹화한 영상이 없습니다.</div>';
  } catch (error) {
    showToast(error.message, true);
  }
}

$("#startRecording").addEventListener("click", async () => {
  if (await post("/api/recording/start")) {
    showToast("수동 영상 녹화를 시작했습니다.");
  }
});

$("#stopRecording").addEventListener("click", async () => {
  if (await post("/api/recording/stop")) {
    showToast("수동 영상 녹화를 종료하고 저장했습니다.");
    refreshVideos();
  }
});

$("#startModel").addEventListener("click", async () => {
  if (await post("/api/model/start")) {
    showToast("새 3-object 체크포인트 로딩을 시작했습니다.");
  }
});

$("#stopModel").addEventListener("click", async () => {
  if (await post("/api/model/stop")) {
    showToast("모델 서버를 종료했습니다.");
  }
});

$("#startInference").addEventListener("click", async () => {
  if (await post("/api/inference/start", {
    duration: Number($("#durationInput").value),
    action_horizon: Number($("#horizonInput").value),
    target_object: $("#targetObjectInput").value,
  })) {
    const selected = targets.find((target) => target.id === $("#targetObjectInput").value);
    showToast((selected ? selected.label : "선택한 물체") + " 추론을 준비합니다. 모델·로봇 연결이 끝나면 바로 모터가 움직입니다.");
  }
});

$("#stopHome").addEventListener("click", async () => {
  if (await post("/api/inference/stop-home")) {
    showToast("추론을 중지하고 시작 자세로 복귀합니다. 복귀 중에는 위험 상황이 아니면 비상 정지를 누르지 마세요.");
  }
});

$("#emergencyStop").addEventListener("click", async () => {
  if (await post("/api/inference/emergency-stop")) {
    showToast("비상 정지 요청을 보냈습니다.", true);
  }
});

$("#returnHome").addEventListener("click", async () => {
  if (await post("/api/robot/return-home")) {
    showToast("팔로워암 원위치 복귀를 시작합니다.");
  }
});

$("#markSuccess").addEventListener("click", async () => {
  if (await post("/api/evaluation/result", { result: "success" })) {
    showToast("현재 평가를 성공으로 기록했습니다.");
  }
});

$("#markFailure").addEventListener("click", async () => {
  const reason = prompt("실패 사유를 입력하세요.", "") || "";
  if (await post("/api/evaluation/result", {
    result: "failure",
    reason,
  })) {
    showToast("현재 평가를 실패로 기록했습니다.", true);
  }
});

$("#refreshVideos").addEventListener("click", refreshVideos);
$("#targetObjectInput").addEventListener("change", () => {
  const selected = targets.find((target) => target.id === $("#targetObjectInput").value);
  $("#taskInstruction").textContent = selected ? selected.instruction : "";
});

$("#videoList").addEventListener("click", (event) => {
  const item = event.target.closest(".video-item");
  if (!item) return;
  $("#videoTitle").textContent = item.dataset.name;
  $("#videoPlayer").src = item.dataset.url;
  $("#videoDialog").showModal();
});

function closeVideo() {
  $("#videoPlayer").pause();
  $("#videoPlayer").removeAttribute("src");
  $("#videoPlayer").load();
  $("#videoDialog").close();
}

$("#closeVideo").addEventListener("click", closeVideo);
$("#videoDialog").addEventListener("click", (event) => {
  if (event.target === $("#videoDialog")) closeVideo();
});

renderJoints(null, null);
refreshStatus();
refreshVideos();
setInterval(refreshStatus, 700);
