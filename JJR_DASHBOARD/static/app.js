const $ = (selector) => document.querySelector(selector);
const api = async (path, options = {}) => {
  // 모든 API 요청을 JSON 방식으로 통일한다.
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "요청에 실패했습니다.");
  return data;
};

let currentState = null;
let selected = { root: "project", path: "", type: "folder" };
let editorTarget = null;
let startedAt = null;
let currentTreeData = null;
const expandedFolders = new Set(["project:", "datasets:"]);

function notify(message, error = false) {
  // 작업 결과를 중앙 안내 영역에 표시한다.
  const notice = $("#notice");
  notice.textContent = message;
  notice.style.borderColor = error ? "var(--red)" : "var(--blue)";
}

function renderState(data) {
  // 녹화 상태와 목표 진행률을 최신 값으로 갱신한다.
  currentState = data;
  const status = data.recorder.status;
  const recording = status === "recording" || status === "starting" || status === "stopping";
  const pending = status === "pending" || status === "error";
  const teleopRunning = data.teleop?.running === true;
  const frontSource = teleopRunning ? "/stream/front" : "http://127.0.0.1:8080/stream/logitech";
  const wristSource = teleopRunning ? "/stream/wrist" : "http://127.0.0.1:8080/stream/hp";
  if ($("#frontCamera").getAttribute("src") !== frontSource) $("#frontCamera").src = frontSource;
  if ($("#wristCamera").getAttribute("src") !== wristSource) $("#wristCamera").src = wristSource;
  $("#datasetTitle").textContent = data.dataset_name;
  const objectInput = $("#targetObjectInput");
  const positionInput = $("#targetPositionInput");
  const objectKeys = Object.keys(data.objects);
  const positionKeys = Object.keys(data.positions);
  if (objectInput.dataset.keys !== objectKeys.join("|")) {
    objectInput.innerHTML = Object.entries(data.objects)
      .map(([key, item]) => `<option value="${key}">${item.label}</option>`).join("");
    objectInput.dataset.keys = objectKeys.join("|");
  }
  if (positionInput.dataset.keys !== positionKeys.join("|")) {
    positionInput.innerHTML = Object.entries(data.positions)
      .map(([key, label]) => `<option value="${key}">${label}</option>`).join("");
    positionInput.dataset.keys = positionKeys.join("|");
  }
  if (document.activeElement !== objectInput) objectInput.value = data.target_object;
  if (document.activeElement !== positionInput) positionInput.value = data.target_position;
  objectInput.disabled = status !== "idle";
  positionInput.disabled = status !== "idle";
  $("#taskInput").value = data.recorder.task || data.task;
  $("#recordBadge").className = `badge ${recording ? "recording" : pending ? "pending" : "idle"}`;
  $("#recordBadge").innerHTML = `<span></span>${recording ? "녹화 중" : pending ? "분류 대기" : "대기"}`;
  $("#systemDot").className = `dot ${recording ? "recording" : "online"}`;
  $("#systemText").textContent = recording ? "RECORDING" : "SYSTEM READY";
  $("#startBtn").disabled = status !== "idle";
  $("#stopBtn").disabled = status !== "recording";
  $("#saveBtn").disabled = status !== "pending";
  $("#discardBtn").disabled = !pending;
  $("#teleopBtn").className = `control teleop ${teleopRunning ? "on" : ""}`;
  $("#teleopBtn").innerHTML = `<span>텔레옵 ${teleopRunning ? "OFF" : "ON"}</span>`;
  $("#teleopBtn").disabled = recording;
  startedAt = recording ? data.recorder.started_at : null;
  const cards = [
    ["success", "✓", "성공 데이터"], ["failure", "×", "실패 데이터"], ["retry", "↻", "재시도 데이터"],
  ];
  $("#goalCards").innerHTML = cards.map(([key, symbol, label]) => {
    const count = data.counts[key];
    const goal = data.goals[key];
    const percent = goal ? Math.min(100, count / goal * 100) : 0;
    return `<article class="goal-card ${key}"><div class="goal-card-head"><div class="goal-label"><span class="goal-symbol">${symbol}</span>${label}</div><span class="goal-value">${count} / ${goal}</span></div><div class="progress"><i style="width:${percent}%"></i></div></article>`;
  }).join("");
  const countTotal = Object.values(data.counts).reduce((a, b) => a + b, 0);
  const goalTotal = Object.values(data.goals).reduce((a, b) => a + b, 0);
  $("#totalProgress").textContent = `${countTotal} / ${goalTotal}`;
  $("#totalBar").style.width = `${goalTotal ? Math.min(100, countTotal / goalTotal * 100) : 0}%`;
  $("#objectBalance").innerHTML = Object.entries(data.objects).map(([key, item]) => {
    const counts = data.object_counts[key];
    const active = key === data.target_object ? " active" : "";
    return `<article class="balance-row${active}"><div><strong>${item.label}</strong><span>${counts.total} / ${data.per_object_goal}</span></div><p>${Object.entries(data.positions).map(([position, label]) => `<span>${label} <b>${counts[position]}</b></span>`).join("")}</p></article>`;
  }).join("");
}

function treeNode(item, root, depth = 0) {
  // 중첩된 폴더 데이터를 탐색기 HTML로 변환한다.
  const folderKey = `${root}:${item.path}`;
  const isFolder = item.type === "folder";
  const isExpanded = isFolder && expandedFolders.has(folderKey);
  const wrapper = document.createElement("div");
  const row = document.createElement("div");
  row.className = `tree-row ${depth === 0 ? "tree-root" : ""} ${selected.root === root && selected.path === item.path ? "selected" : ""}`;
  row.style.paddingLeft = `${8 + depth * 14}px`;
  const button = document.createElement("button");
  button.setAttribute("aria-expanded", isFolder ? String(isExpanded) : "false");
  button.innerHTML = `<span class="tree-icon">${isFolder ? (isExpanded ? "▾" : "▸") : "·"}</span>${depth === 0 ? (root === "project" ? "LebotJJR" : "NAS Datasets") : item.name}`;
  button.onclick = async () => {
    selected = { root, path: item.path, type: item.type };
    if (isFolder) {
      if (isExpanded) expandedFolders.delete(folderKey);
      else expandedFolders.add(folderKey);
      renderTree();
    } else {
      await openFile(root, item.path);
    }
  };
  row.appendChild(button);
  wrapper.appendChild(row);
  if (isExpanded && item.children) item.children.forEach((child) => wrapper.appendChild(treeNode(child, root, depth + 1)));
  return wrapper;
}

function renderTree() {
  // 저장된 접힘 상태를 유지한 채 파일 트리를 다시 그린다.
  if (!currentTreeData) return;
  const tree = $("#tree");
  tree.innerHTML = "";
  tree.appendChild(treeNode(currentTreeData.project, "project"));
  tree.appendChild(treeNode(currentTreeData.datasets, "datasets"));
}

async function refreshTree() {
  // NAS와 프로젝트의 최신 폴더 구조를 다시 읽는다.
  try {
    currentTreeData = await api("/api/tree");
    renderTree();
  } catch (error) { notify(error.message, true); }
}

async function refreshEpisodes() {
  // 최근 에피소드와 분류 및 삭제 버튼을 갱신한다.
  try {
    const data = await api("/api/episodes");
    $("#recentList").innerHTML = data.episodes.length
      ? data.episodes.slice(0, 20).map((episode) => {
        const detail = episode.target_object_label
          ? `${episode.target_object_label} · ${episode.target_position_label || episode.target_position}`
          : episode.task;
        return `<div class="recent-item"><div><strong>${episode.category_label} · ${episode.name}</strong><small>${detail}</small><small>${episode.saved_at.replace("T", " ")}</small></div><button class="episode-delete" data-category="${episode.category}" data-name="${episode.name}" title="에피소드 삭제">삭제</button></div>`;
      }).join("")
      : '<p class="empty">아직 저장된 데이터가 없습니다.</p>';
    document.querySelectorAll(".episode-delete").forEach((button) => button.onclick = () => deleteEpisode(button.dataset.category, button.dataset.name));
  } catch (error) { notify(error.message, true); }
}

async function deleteEpisode(category, name) {
  // 확인 후 에피소드 전체를 NAS 휴지통으로 이동한다.
  if (!confirm(`${name} 에피소드 전체를 휴지통으로 이동할까요?`)) return;
  try {
    await api("/api/episode/delete", { method: "POST", body: JSON.stringify({ category, name }) });
    notify("에피소드 전체를 휴지통으로 이동했습니다.");
    await Promise.all([pollState(), refreshTree(), refreshEpisodes()]);
  } catch (error) { notify(error.message, true); }
}

async function openFile(root, path) {
  // 선택한 텍스트 파일을 편집 창에 연다.
  try {
    const data = await api(`/api/file?root=${encodeURIComponent(root)}&path=${encodeURIComponent(path)}`);
    editorTarget = { root, path };
    $("#editorPath").textContent = `${root}/${path}`;
    $("#editorText").value = data.content;
    $("#editorDialog").showModal();
  } catch (error) { notify(error.message, true); }
}

async function pollState() {
  // 서버 상태를 주기적으로 받아 화면을 실시간으로 유지한다.
  try { renderState(await api("/api/state")); } catch (error) { notify(error.message, true); }
}

async function recordAction(action, body = {}) {
  // 녹화 시작과 중지 및 저장 요청을 공통 처리한다.
  try {
    if (action === "start") {
      await api("/api/settings", { method: "POST", body: JSON.stringify({
        target_object: $("#targetObjectInput").value,
        target_position: $("#targetPositionInput").value,
      }) });
    }
    await api(`/api/record/${action}`, { method: "POST", body: JSON.stringify(body) });
    notify(action === "start" ? "녹화를 시작합니다." : action === "stop" ? "에피소드를 정리하고 있습니다." : "데이터를 저장했습니다.");
    await pollState();
    await refreshTree();
    await refreshEpisodes();
  } catch (error) { notify(error.message, true); }
}

async function persistCaptureSelection() {
  if (!currentState || currentState.recorder.status !== "idle") return;
  const targetObject = $("#targetObjectInput").value;
  const targetPosition = $("#targetPositionInput").value;
  $("#taskInput").value = currentState.objects[targetObject].task;
  try {
    await api("/api/settings", { method: "POST", body: JSON.stringify({
      target_object: targetObject,
      target_position: targetPosition,
    }) });
    await pollState();
  } catch (error) { notify(error.message, true); }
}

$("#targetObjectInput").onchange = persistCaptureSelection;
$("#targetPositionInput").onchange = persistCaptureSelection;
$("#startBtn").onclick = () => recordAction("start");
$("#teleopBtn").onclick = async () => {
  // 버튼 하나로 텔레옵 연결과 해제를 전환한다.
  const action = currentState.teleop?.running ? "off" : "on";
  try {
    await api(`/api/teleop/${action}`, { method: "POST", body: "{}" });
    notify(action === "on" ? "텔레옵을 연결하고 있습니다." : "텔레옵을 종료했습니다.");
    await pollState();
  } catch (error) { notify(error.message, true); }
};
$("#stopBtn").onclick = () => recordAction("stop");
$("#saveBtn").onclick = () => $("#saveDialog").showModal();
$("#discardBtn").onclick = async () => { if (confirm("이 에피소드를 휴지통으로 이동할까요?")) await recordAction("discard"); };
document.querySelectorAll(".classify").forEach((button) => button.onclick = async (event) => {
  // 선택한 성공 유형으로 에피소드를 최종 저장한다.
  event.preventDefault();
  $("#saveDialog").close();
  await recordAction("save", { category: button.value });
});

document.addEventListener("keydown", (event) => {
  // 숫자 키패드 단축키를 입력 요소 밖에서만 처리한다.
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName) || document.querySelector("dialog[open]")) return;
  if (event.code === "Numpad1" && !$("#startBtn").disabled) $("#startBtn").click();
  if (event.code === "Numpad2" && !$("#stopBtn").disabled) $("#stopBtn").click();
  if (event.code === "Numpad3" && !$("#saveBtn").disabled) $("#saveBtn").click();
});

$("#newFile").onclick = () => createEntry("file");
$("#newFolder").onclick = () => createEntry("folder");
$("#refreshTree").onclick = refreshTree;

async function createEntry(type) {
  // 선택한 폴더 아래에 새 파일이나 폴더를 만든다.
  const parent = selected.type === "folder" ? selected.path : selected.path.split("/").slice(0, -1).join("/");
  const name = prompt(type === "folder" ? "새 폴더 이름" : "새 파일 이름");
  if (!name) return;
  try {
    await api("/api/fs/create", { method: "POST", body: JSON.stringify({ root: selected.root, parent, name, type }) });
    await refreshTree();
  } catch (error) { notify(error.message, true); }
}

$("#writeFile").onclick = async () => {
  // 편집한 텍스트 파일 내용을 저장한다.
  try {
    await api("/api/fs/write", { method: "POST", body: JSON.stringify({ ...editorTarget, content: $("#editorText").value }) });
    notify("파일을 저장했습니다.");
  } catch (error) { notify(error.message, true); }
};

$("#renameEntry").onclick = async () => {
  // 선택한 파일의 이름을 안전하게 변경한다.
  const name = prompt("새 이름", editorTarget.path.split("/").pop());
  if (!name) return;
  try {
    await api("/api/fs/rename", { method: "POST", body: JSON.stringify({ ...editorTarget, name }) });
    $("#editorDialog").close();
    await refreshTree();
  } catch (error) { notify(error.message, true); }
};

$("#deleteEntry").onclick = async () => {
  // 선택한 파일을 영구 삭제 대신 휴지통으로 이동한다.
  if (!confirm("선택한 항목을 휴지통으로 이동할까요?")) return;
  try {
    await api("/api/fs/delete", { method: "POST", body: JSON.stringify(editorTarget) });
    $("#editorDialog").close();
    await refreshTree();
  } catch (error) { notify(error.message, true); }
};

$("#settingsBtn").onclick = () => {
  // 현재 설정값을 설정 창 입력란에 채운다.
  $("#datasetNameInput").value = currentState.dataset_name;
  $("#robotPortInput").value = currentState.robot_port;
  $("#teleopPortInput").value = currentState.teleop_port;
  $("#successGoal").value = currentState.goals.success;
  $("#failureGoal").value = currentState.goals.failure;
  $("#retryGoal").value = currentState.goals.retry;
  $("#settingsDialog").showModal();
};

$("#applySettings").onclick = async () => {
  // 데이터 이름과 포트 및 목표량을 NAS 설정에 반영한다.
  const payload = {
    dataset_name: $("#datasetNameInput").value,
    robot_port: $("#robotPortInput").value,
    teleop_port: $("#teleopPortInput").value,
    goals: { success: +$("#successGoal").value, failure: +$("#failureGoal").value, retry: +$("#retryGoal").value },
  };
  try {
    await api("/api/settings", { method: "POST", body: JSON.stringify(payload) });
    $("#settingsDialog").close();
    await pollState();
  } catch (error) { notify(error.message, true); }
};

setInterval(() => {
  // 현재 시간과 녹화 경과 시간을 갱신한다.
  $("#clock").textContent = new Date().toLocaleTimeString("ko-KR", { hour12: false });
  const elapsed = startedAt ? Math.max(0, Date.now() / 1000 - startedAt) : 0;
  $("#timer").textContent = `${String(Math.floor(elapsed / 60)).padStart(2, "0")}:${String(Math.floor(elapsed % 60)).padStart(2, "0")}.${Math.floor(elapsed * 10) % 10}`;
  $("#timelineFill").style.width = startedAt ? `${(elapsed * 3) % 100}%` : "0";
}, 100);

pollState();
refreshTree();
refreshEpisodes();
setInterval(pollState, 1000);
setInterval(refreshTree, 5000);
setInterval(refreshEpisodes, 5000);

// 상태 API, 파일 트리 API, 녹화 API를 분리해 화면 갱신과 장비 제어가 서로 막히지 않게 구성했다.
