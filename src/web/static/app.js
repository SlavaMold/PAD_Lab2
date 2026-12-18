"use strict";
const $ = id => document.getElementById(id);
let sessionId = null, requestId = null, busy = false, ready = false, started = 0, lastEvents = [], polling = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
async function api(path, body) {
  const response = await fetch(path, {method: body === undefined ? "GET" : "POST", cache: "no-store",
    headers: body === undefined ? {} : {"Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Не удалось выполнить запрос");
  return data;
}
function error(message) { $("error").textContent = message || ""; $("error").hidden = !message; }
function controls() {
  $("query").disabled = !ready || busy;
  $("send").disabled = !ready || busy || !sessionId;
  document.querySelectorAll("[data-question]").forEach(button => button.disabled = !ready || busy);
}
function tracing(status) {
  const labels = {disabled: "Langfuse: отключён", connected: "Langfuse: подключён", unavailable: "Langfuse: недоступен", initializing: "Langfuse: проверка…"};
  $("tracing").textContent = labels[status.state] || labels.initializing;
  if (status.state === "connected") $("tracing").textContent += status.capture_content ? " · с текстами" : " · без текстов";
}
function message(role, text) {
  $("welcome").hidden = true;
  const item = element("article", undefined, `message ${role}`);
  if (role === "user") item.textContent = text;
  else item.append(element("div", "Кулинарный помощник", "author"));
  $("messages").append(item);
  return item;
}
// Небольшое подмножество Markdown через DOM; HTML модели никогда не исполняется.
function inline(node, text) {
  text.split(/(\*\*[^*]+\*\*)/g).forEach(part => {
    if (part.startsWith("**") && part.endsWith("**")) node.append(element("strong", part.slice(2, -2)));
    else node.append(document.createTextNode(part));
  });
}
function answerText(text) {
  const block = element("div", undefined, "answer");
  let list = null, kind = null;
  for (const line of text.split("\n")) {
    if (!line.trim()) { list = null; kind = null; continue; }
    const bullet = line.match(/^\s*(?:[-*]\s+|\d+[.)]\s+)(.+)$/);
    if (bullet) {
      const nextKind = /^\s*\d/.test(line) ? "ol" : "ul";
      if (!list || kind !== nextKind) { list = element(nextKind); block.append(list); kind = nextKind; }
      const item = element("li"); inline(item, bullet[1]); list.append(item);
    } else {
      list = null; kind = null;
      const heading = line.match(/^#{1,6}\s+(.+)$/);
      const item = element(heading ? "h3" : "p"); inline(item, heading ? heading[1] : line); block.append(item);
    }
  }
  return block;
}
function mergedEvents(events) {
  const rows = new Map();
  events.filter(event => event.name !== "rag-request").forEach(event => rows.set(event.name, event));
  return [...rows.values()];
}
function stageList(target, events) {
  target.replaceChildren();
  mergedEvents(events).forEach(event => {
    const row = element("li", undefined, event.status);
    const mark = event.status === "done" ? "✓ " : event.status === "running" ? "◌ " : "! ";
    row.append(element("span", mark + event.label));
    row.append(element("span", event.seconds === undefined ? "" : `${event.seconds.toFixed(1)} с`));
    target.append(row);
  });
}
function showAnswer(data) {
  const item = message("assistant"); item.append(answerText(data.answer));
  if (data.sources.length) {
    const sources = element("details", undefined, "sources");
    sources.append(element("summary", `Источники · ${data.sources.length}`));
    data.sources.forEach(source => {
      const section = element("div", undefined, "source");
      section.append(element("strong", `[${source.number}] ${source.title}`), element("small", source.label), element("pre", source.text));
      sources.append(section);
    }); item.append(sources);
  }
  const meta = element("div", undefined, "meta");
  meta.append(element("span", data.status === "answered" ? "Проверено по источникам" : "В базе недостаточно подтверждений"), element("span", `${data.seconds.toFixed(1)} с`));
  if (data.stats.eval_count !== undefined) meta.append(element("span", `${data.stats.eval_count} токенов ответа`));
  if (data.trace_url) {
    try {
      const url = new URL(data.trace_url);
      if (url.protocol === "https:" || (url.protocol === "http:" && ["localhost", "127.0.0.1"].includes(url.hostname))) {
        const link = element("a", "Открыть трассу в Langfuse ↗"); link.href = url.href; link.target = "_blank"; link.rel = "noopener noreferrer"; meta.append(link);
      }
    } catch (_) { /* Неправильный адрес не публикуем. */ }
  }
  item.append(meta);
  const details = element("details", undefined, "trace-details");
  details.append(element("summary", "Как получен ответ"));
  const rows = element("ol"); stageList(rows, lastEvents); details.append(rows); item.append(details);
  tracing(data.langfuse); item.scrollIntoView({behavior: "smooth", block: "start"});
}
async function clearChat() {
  const old = sessionId; sessionId = null; requestId = null;
  if (old) await api(`/api/session/${old}/close`, {}).catch(() => {});
  busy = false; lastEvents = []; $("messages").replaceChildren(); $("welcome").hidden = false;
  $("progress").hidden = true; error(""); $("query").value = "";
  try { sessionId = (await api("/api/session", {})).session_id; } catch (failure) { error(failure.message); }
  controls();
}
async function send(event) {
  event.preventDefault();
  const query = $("query").value.trim(); if (!query || !ready || busy || !sessionId) return;
  const current = sessionId;
  busy = true; requestId = null; controls(); error("");
  try {
    const accepted = await api(`/api/session/${current}/ask`, {query});
    if (sessionId !== current) return;
    requestId = accepted.request_id;
    message("user", query); $("query").value = ""; $("query").style.height = "auto";
    started = Date.now(); $("stages").replaceChildren(); $("progress").hidden = false;
    $("progress").scrollIntoView({behavior: "smooth", block: "center"});
  } catch (failure) { if (sessionId === current) { busy = false; controls(); error(failure.message); } }
}
async function poll() {
  if (polling) return; polling = true;
  try {
    const state = await api("/api/status");
    ready = state.state === "ready"; tracing(state.langfuse);
    $("status").textContent = ready ? "Готов к вопросам" : state.state === "error" ? "Нужна настройка" : "Подготовка…";
    $("status").className = ready ? "badge ready" : "badge";
    $("setup").hidden = ready; $("setup-message").textContent = state.message;
    $("setup-title").textContent = state.state === "error" ? "Не удалось подготовить систему" : "Готовим всё для вашего вопроса";
    $("setup-steps").replaceChildren(...state.steps.map(step => element("li", step)));
    if (sessionId) {
      const current = sessionId;
      const progress = await api(`/api/session/${current}`);
      if (sessionId !== current) return;
      if (busy && requestId && progress.request_id === requestId) {
        lastEvents = progress.events; stageList($("stages"), lastEvents);
        $("elapsed").textContent = `${Math.floor((Date.now() - started) / 1000)} с`;
        if (!progress.active) {
          busy = false; requestId = null; $("progress").hidden = true;
          if (progress.result) showAnswer(progress.result);
          if (progress.error) error(progress.error);
        }
      }
    }
    controls();
  } catch (failure) { error(failure.message); }
  finally { polling = false; }
}
$("form").addEventListener("submit", send);
$("clear").addEventListener("click", clearChat);
$("query").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("form").requestSubmit(); } });
$("query").addEventListener("input", event => { event.target.style.height = "auto"; event.target.style.height = `${Math.min(150, event.target.scrollHeight)}px`; });
document.querySelectorAll("[data-question]").forEach(button => button.addEventListener("click", () => { $("query").value = button.dataset.question; $("form").requestSubmit(); }));
window.addEventListener("pagehide", () => { if (sessionId) navigator.sendBeacon(`/api/session/${sessionId}/close`, ""); sessionId = null; });
// Возврат через back/forward cache также создаёт чистую сессию.
window.addEventListener("pageshow", event => { if (event.persisted) clearChat(); });
clearChat().then(poll);
setInterval(poll, 1500);
