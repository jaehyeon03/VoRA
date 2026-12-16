const $ = (selector) => document.querySelector(selector);
let recorder = null;
let stream = null;
let chunks = [];
let recordTimer = null;
let busy = false;
let generation = 0;
let stopwatch = null;
let stopwatchTimer = null;
let statusPollTimer = null;
let statusInFlight = false;
let statusRefreshPending = false;
let robotBusy = false;
let serverAvailable = false;
let micPending = false;

function updateMic() {
  const recording = recorder?.state === "recording";
  $("#micButton").disabled = !recording && (busy || micPending || robotBusy || !serverAvailable);
}

function paintStopwatch() {
  if (!stopwatch || stopwatch.finished) return;
  const seconds = (performance.now() - stopwatch.startedAt) / 1000;
  $("#stopwatchSeconds").textContent = seconds.toFixed(1);
}

function resetStopwatch() {
  clearInterval(stopwatchTimer);
  stopwatchTimer = null;
  stopwatch = null;
  $("#stopwatchSeconds").textContent = "0.0";
  $("#stopwatchStatus").textContent = "녹음 종료 후 측정합니다.";
}

function startStopwatch() {
  resetStopwatch();
  stopwatch = { startedAt: performance.now(), generation, target: null, executionAccepted: false };
  $("#stopwatchStatus").textContent = "추론 시작을 기다리는 중…";
  stopwatchTimer = setInterval(paintStopwatch, 100);
}

function finishStopwatch(message) {
  if (!stopwatch || stopwatch.finished) return;
  paintStopwatch();
  stopwatch.finished = true;
  clearInterval(stopwatchTimer);
  stopwatchTimer = null;
  $("#stopwatchStatus").textContent = message;
}

function waitingForMotion() {
  return stopwatch && !stopwatch.finished && stopwatch.generation === generation;
}

async function api(path, options = {}) {
  let response, payload;
  try {
    response = await fetch(path, { credentials: "same-origin", ...options });
    payload = await response.json();
  } catch (error) {
    throw new Error("서버에 연결하지 못했습니다. 인터넷 연결과 운영자의 서버 실행 상태를 확인해 주세요.");
  }
  if (!response.ok) {
    const error = new Error(payload.error || "요청에 실패했습니다.");
    error.status = response.status;
    if (response.status === 401) displayAuthenticated(false);
    throw error;
  }
  return payload;
}

function post(path, data) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
}

function feedback(message, isError = false) {
  $("#feedback").textContent = message;
  $("#feedback").className = isError ? "feedback error" : "feedback";
  if (isError && !$("#controlView").hidden && window.matchMedia("(max-width: 699px)").matches) {
    $("#feedback").scrollIntoView({ block: "center" });
  }
}

function setFlow(text) { $("#flowStatus").textContent = text; }

async function refreshStatus() {
  if ($("#controlView").hidden) return;
  if (statusInFlight) {
    statusRefreshPending = true;
    return;
  }
  statusRefreshPending = false;
  clearTimeout(statusPollTimer);
  statusInFlight = true;
  const measuredCommand = waitingForMotion() && stopwatch.executionAccepted ? stopwatch : null;
  try {
    const status = await api("/api/voice/status");
    const run = status.inference || {};
    serverAvailable = !!status.checkpoint_ready;
    robotBusy = ["preparing", "starting", "running", "stopping", "returning"].includes(run.status);
    $("#availability").textContent = robotBusy
      ? "로봇 사용 중 · 동작이 끝나면 다시 말씀해 주세요."
      : serverAvailable ? "사용 가능 · 녹음 버튼을 눌러 주세요." : "로봇 준비 중 · 운영자에게 문의해 주세요.";
    updateMic();
    const labels = {
      idle: "대기", preparing: "모델 준비 중", starting: "로봇 연결 중",
      running: "로봇 동작 중", stopping: "중지 처리 중",
      returning: "원위치 복귀 중", done: "평가 완료", stopped: "중지됨", error: "오류",
    };
    $("#robotStatus").textContent = labels[run.status] || run.status || "대기";
    $("#connection").textContent = status.checkpoint_ready ? "체크포인트 준비" : "체크포인트 확인 필요";
    $("#connection").className = status.checkpoint_ready ? "status ready" : "status";
    if (run.error) feedback(run.error, true);
    // Only a status request made after this command was accepted can stop its
    // timer. An older request or another run must not supply the finish event.
    if (measuredCommand && measuredCommand === stopwatch && waitingForMotion()
        && run.target_object === stopwatch.target) {
      if (run.status === "running") {
        // running marks inference start; the first motor command can arrive
        // later after the model produces its first action chunk.
        finishStopwatch("추론 시작 · 측정 완료");
      } else if (["error", "stopped", "stopping"].includes(run.status)) {
        finishStopwatch("측정 취소 · 로봇 실행이 중단되었습니다.");
      } else if (["returning", "done"].includes(run.status)) {
        finishStopwatch("측정 미완료 · 추론 시작 시점을 확인하지 못했습니다.");
      }
    }
  } catch (error) {
    serverAvailable = false;
    updateMic();
    $("#availability").textContent = "연결이 끊겼습니다. 서버와 인터넷 연결을 확인해 주세요.";
    $("#connection").textContent = "추론 서버 연결 오류";
    $("#connection").className = "status error";
  } finally {
    statusInFlight = false;
    // An execute response may arrive during an older status request. Follow it
    // immediately with a fresh request instead of waiting another polling cycle.
    statusPollTimer = setTimeout(refreshStatus, statusRefreshPending ? 0 : waitingForMotion() ? 100 : 2000);
  }
}

function displayAuthenticated(authenticated) {
  $("#loginView").hidden = authenticated;
  $("#controlView").hidden = !authenticated;
  if (authenticated) {
    document.body.classList.add("authenticated");
    $("#loginFeedback").textContent = "";
    refreshStatus();
  } else {
    document.body.classList.remove("authenticated");
    serverAvailable = false;
    busy = false;
    generation += 1;
    if (recorder?.state === "recording") finishRecording(false);
    finishStopwatch("측정 취소 · 로그인이 필요합니다.");
    $("#loginFeedback").textContent = "사이트 비밀번호로 접속해 주세요.";
    updateMic();
  }
}

async function initialize() {
  const qrToken = new URLSearchParams(location.hash.slice(1)).get("join");
  if (qrToken !== null) {
    // Remove the QR credential from the address bar before any network request.
    history.replaceState(null, "", location.pathname + location.search);
    $("#connection").textContent = "QR로 접속 중";
  }
  try {
    if (qrToken !== null) {
      await post("/api/qr-login", { token: qrToken });
      displayAuthenticated(true);
      return;
    }
    const result = await api("/api/auth");
    displayAuthenticated(result.authenticated);
  } catch (error) {
    displayAuthenticated(false);
    $("#loginFeedback").textContent = error.message;
  }
}

$("#loginForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await post("/api/login", { code: $("#accessCode").value });
    $("#accessCode").value = "";
    displayAuthenticated(true);
  } catch (error) {
    $("#loginFeedback").textContent = error.message;
  }
});

async function processRecording(blob, mimeType, issuedGeneration) {
  busy = true;
  $("#micButton").disabled = true;
  setFlow("음성 인식 중");
  feedback("음성을 분석하고 있습니다.");
  try {
    const bytes = await blob.arrayBuffer();
    const result = await api("/api/voice/interpret", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-Audio-Mime": mimeType },
      body: bytes,
    });
    if (issuedGeneration !== generation) return;
    $("#transcript").textContent = result.transcript;
    $("#selectedTarget").textContent = result.target_label;
    $("#canonicalTask").textContent = result.instruction;
    if (window.matchMedia("(max-width: 699px)").matches) $(".result-panel").scrollIntoView({ block: "start" });
    if (waitingForMotion()) stopwatch.target = result.target_object;
    setFlow("선택 완료");
    feedback("물체를 선택했습니다. 20초 추론을 자동으로 시작합니다.");
    // Let Safari paint the selected target before making the start request.
    await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
    if (issuedGeneration !== generation) return;
    await post("/api/voice/execute", { command_id: result.command_id });
    robotBusy = true;
    if (issuedGeneration !== generation) return;
    if (waitingForMotion()) stopwatch.executionAccepted = true;
    setFlow("추론 시작");
    feedback("모델·로봇 연결이 끝나면 바로 추론이 시작됩니다.");
    refreshStatus();
  } catch (error) {
    if (issuedGeneration !== generation) return;
    finishStopwatch("측정 취소 · 명령을 실행하지 못했습니다.");
    setFlow("실행 안 함");
    feedback(error.message, true);
  } finally {
    if (issuedGeneration === generation) {
      busy = false;
      updateMic();
    }
  }
}

function finishRecording(measure = true) {
  if (!recorder || recorder.state === "inactive") return;
  if (measure) startStopwatch();
  clearTimeout(recordTimer);
  busy = true;
  $("#micButton").disabled = true;
  recorder.stop();
  $("#micButton").classList.remove("recording");
  $("#micLabel").textContent = "눌러서 말하기";
  $("#micButton").setAttribute("aria-label", "녹음 시작");
}

$("#micButton").addEventListener("click", async () => {
  if (recorder && recorder.state === "recording") return finishRecording();
  if (busy || micPending || robotBusy || !serverAvailable) return;
  micPending = true;
  updateMic();
  const issuedGeneration = ++generation;
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw new Error("마이크 녹음을 사용할 수 없습니다. QR의 HTTPS 주소를 iPhone Safari 또는 Android Chrome에서 열어 주세요.");
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (issuedGeneration !== generation) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
      return;
    }
    const preferred = ["audio/mp4", "audio/webm", "audio/ogg"].find((type) => MediaRecorder.isTypeSupported?.(type));
    recorder = preferred ? new MediaRecorder(stream, { mimeType: preferred }) : new MediaRecorder(stream);
    chunks = [];
    resetStopwatch();
    $("#transcript").textContent = "음성 명령을 기다리고 있습니다.";
    $("#selectedTarget").textContent = "—";
    $("#canonicalTask").textContent = "";
    recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
    recorder.onstop = () => {
      const type = recorder.mimeType || chunks[0]?.type || preferred || "";
      const blob = new Blob(chunks, { type });
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
      recorder = null;
      if (issuedGeneration !== generation) {
        busy = false;
        updateMic();
        return;
      }
      processRecording(blob, type, issuedGeneration);
    };
    recorder.start();
    $("#micButton").classList.add("recording");
    $("#micLabel").textContent = "눌러서 녹음 종료";
    $("#micButton").setAttribute("aria-label", "녹음 종료");
    setFlow("녹음 중");
    feedback("말씀해 주세요.");
    recordTimer = setTimeout(finishRecording, 10000);
  } catch (error) {
    if (stream) stream.getTracks().forEach((track) => track.stop());
    stream = null;
    setFlow("녹음 오류");
    feedback(error.name === "NotAllowedError"
      ? "마이크 권한이 필요합니다. 브라우저의 사이트 설정에서 마이크를 허용한 뒤 다시 눌러 주세요."
      : error.name === "NotFoundError" ? "마이크를 찾지 못했습니다. 휴대폰의 마이크 상태를 확인해 주세요." : error.message, true);
  } finally {
    micPending = false;
    updateMic();
  }
});

async function stopRobot(emergency) {
  finishStopwatch("측정 취소 · 중지 요청");
  generation += 1;
  if (recorder?.state === "recording") finishRecording(false);
  busy = false;
  updateMic();
  try {
    await post(emergency ? "/api/voice/emergency-stop" : "/api/voice/stop-home", {});
    setFlow(emergency ? "비상 정지 요청" : "중지 후 복귀 요청");
    feedback(emergency ? "토크 해제를 요청했습니다." : "추론 중지와 원위치 복귀를 요청했습니다.");
    refreshStatus();
  } catch (error) { feedback(error.message, true); }
}

$("#stopHome").addEventListener("click", () => stopRobot(false));
$("#emergencyStop").addEventListener("click", () => stopRobot(true));
initialize();
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshStatus();
});
