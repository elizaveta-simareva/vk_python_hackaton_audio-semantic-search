"use strict";

const fileInput = document.getElementById("file");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const statusBadge = document.getElementById("statusBadge");
const statusText = document.getElementById("statusText");
const errorBox = document.getElementById("errorBox");
const lectureIdEl = document.getElementById("lectureId");
const taskIdEl = document.getElementById("taskId");
const lectureInput = document.getElementById("lectureInput");
const queryEl = document.getElementById("query");
const searchBtn = document.getElementById("searchBtn");
const searchStatus = document.getElementById("searchStatus");
const resultsEl = document.getElementById("results");

const STATUS_LABELS = {
  pending: "В очереди",
  processing: "Обрабатывается",
  completed: "Готово",
  failed: "Ошибка",
};

function setBadge(status) {
  statusBadge.textContent = STATUS_LABELS[status] || status;
  statusBadge.className = "badge " + status;
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

async function readError(resp) {
  try {
    const data = await resp.json();
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) {
      return data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    }
    return JSON.stringify(data);
  } catch {
    return resp.statusText || "Ошибка " + resp.status;
  }
}

function formatTime(seconds) {
  if (seconds == null || Number.isNaN(seconds)) return "—";
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function handleStatus(data) {
  setBadge(data.status);
  if (data.status === "completed") {
    statusText.textContent = "Обработка завершена — можно задавать вопросы.";
  } else if (data.status === "failed") {
    statusText.textContent = "Обработка не удалась.";
    if (data.error) showError(data.error);
  } else {
    statusText.textContent = "Идёт обработка…";
  }
}

async function streamStatus(taskId) {
  hideError();
  let resp;
  try {
    resp = await fetch(`/api/tasks/${taskId}/stream`);
  } catch {
    statusText.textContent = "Не удалось подключиться к стриму статуса.";
    return;
  }
  if (!resp.ok) {
    statusText.textContent = await readError(resp);
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const line = raw.split("\n").find((l) => l.startsWith("data: "));
      if (!line) continue;

      let data;
      try {
        data = JSON.parse(line.slice(6));
      } catch {
        continue;
      }
      handleStatus(data);
      if (data.status === "completed" || data.status === "failed") {
        return;
      }
    }
  }
}

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) {
    uploadStatus.textContent = "Выберите файл.";
    return;
  }
  uploadBtn.disabled = true;
  uploadStatus.textContent = "Загружаем…";
  hideError();

  const form = new FormData();
  form.append("file", file);

  try {
    const resp = await fetch("/api/lectures", { method: "POST", body: form });
    if (!resp.ok) {
      uploadStatus.textContent = "";
      showError(await readError(resp));
      return;
    }
    const data = await resp.json();
    taskIdEl.textContent = data.task_id;
    lectureIdEl.textContent = data.lecture_id;
    lectureInput.value = data.lecture_id;
    uploadStatus.textContent = "Файл принят, задача поставлена.";
    setBadge(data.status);
    streamStatus(data.task_id);
  } catch (e) {
    showError("Ошибка сети: " + e.message);
  } finally {
    uploadBtn.disabled = false;
  }
});

searchBtn.addEventListener("click", async () => {
  const lecture_id = lectureInput.value.trim();
  const query = queryEl.value.trim();
  if (!lecture_id) {
    searchStatus.textContent = "Укажите lecture_id.";
    return;
  }
  if (!query) {
    searchStatus.textContent = "Введите вопрос.";
    return;
  }

  searchBtn.disabled = true;
  searchStatus.textContent = "Ищем…";
  resultsEl.innerHTML = "";

  try {
    const resp = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lecture_id, query }),
    });
    if (!resp.ok) {
      searchStatus.textContent = "";
      showError(await readError(resp));
      return;
    }

    const data = await resp.json();
    searchStatus.textContent = "";
    if (!data.results.length) {
      searchStatus.textContent = "Ничего не найдено.";
      return;
    }

    for (const r of data.results) {
      const li = document.createElement("li");
      li.className = "result";

      const time = document.createElement("div");
      time.className = "timecode";
      time.textContent = `${formatTime(r.start)} – ${formatTime(r.end)}`;

      const text = document.createElement("div");
      text.className = "text";
      text.textContent = r.text;

      li.appendChild(time);
      li.appendChild(text);

      if (r.score != null) {
        const score = document.createElement("div");
        score.className = "score";
        score.textContent = "релевантность: " + Number(r.score).toFixed(3);
        li.appendChild(score);
      }

      resultsEl.appendChild(li);
    }
  } catch (e) {
    showError("Ошибка сети: " + e.message);
  } finally {
    searchBtn.disabled = false;
  }
});
