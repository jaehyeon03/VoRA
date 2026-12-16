"use strict";
document.querySelector("#dashboardLogin").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = document.querySelector("#dashboardSubmit");
  const message = document.querySelector("#dashboardError");
  const input = document.querySelector("#dashboardCode");
  button.disabled = true;
  message.textContent = "";
  try {
    const response = await fetch("/api/login", {
      method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: input.value }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "접속하지 못했습니다.");
    input.value = "";
    window.location.replace("/dashboard/");
  } catch (error) {
    message.className = "feedback error";
    message.textContent = error.message || "연결을 확인해 주세요.";
    button.disabled = false;
  }
});
