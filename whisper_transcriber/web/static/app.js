const $ = (id) => document.getElementById(id);
const state = { prompts: [], currentName: null, busy: false, history: [] };

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 2200);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // Fallback for non-secure contexts (e.g. opened via LAN IP).
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  toast("Copied to clipboard");
}

// ---- Model status -------------------------------------------------------
async function pollStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    const el = $("status");
    if (s.error) {
      el.className = "pill error"; el.textContent = "Model error"; el.title = s.error;
    } else if (s.loaded) {
      el.className = "pill ready"; el.textContent = `Ready · ${s.device}`; el.title = s.model;
      return;
    } else {
      el.className = "pill loading"; el.textContent = "Loading model…";
    }
  } catch { /* server restarting */ }
  setTimeout(pollStatus, 2000);
}

// ---- Transcription ------------------------------------------------------
function setBusy(on, text = "Transcribing…") {
  state.busy = on;
  $("busy").hidden = !on;
  $("busy-text").textContent = text;
  $("rec-btn").disabled = on;
  $("drop").style.pointerEvents = on ? "none" : "";
}

async function transcribe(blob, filename, name, kind = "upload") {
  if (state.busy) return;
  const form = new FormData();
  form.append("file", blob, filename);
  form.append("name", name || filename);
  form.append("language", $("language").value);
  form.append("task", $("task").value);
  form.append("kind", kind);

  setBusy(true, `Transcribing ${name || filename}…`);
  const started = Date.now();
  const ticker = setInterval(() => {
    $("busy-text").textContent = `Transcribing ${name || filename}… ${Math.round((Date.now() - started) / 1000)}s`;
  }, 1000);
  try {
    const res = await fetch("/api/transcribe", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    showTranscript(data.saved_as, data.text,
      `${fmtTime(data.audio_seconds)} audio · ${data.elapsed_seconds}s` +
      (data.recording ? ` · audio: recordings/${data.recording}` : ""));
    loadHistory();
  } catch (e) {
    toast("Error: " + e.message);
  } finally {
    clearInterval(ticker);
    setBusy(false);
  }
}

function showTranscript(name, text, meta = "") {
  state.currentName = name;
  $("text").value = text;
  $("result-title").textContent = name || "Transcript";
  $("result-meta").textContent = meta;
  document.querySelectorAll("#history li").forEach((li) =>
    li.classList.toggle("active", li.dataset.name === name));
}

// ---- Recording ----------------------------------------------------------
const rec = { recorder: null, chunks: [], start: 0, timer: null };

function fmtTime(sec) {
  sec = Math.round(sec);
  return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
}

function pickMime() {
  const types = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4", "audio/webm"];
  return types.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
}

async function toggleRecording() {
  if (rec.recorder && rec.recorder.state === "recording") {
    rec.recorder.stop();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("Microphone needs http://localhost (browsers block it on plain-http LAN addresses)");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    toast("Microphone unavailable: " + e.message);
    return;
  }
  const mime = pickMime();
  rec.recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : {});
  rec.chunks = [];
  rec.recorder.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
  rec.recorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    clearInterval(rec.timer);
    $("rec-btn").classList.remove("on");
    $("rec-label").textContent = "Record";
    $("rec-time").textContent = "Click to start";
    const type = rec.recorder.mimeType || "audio/webm";
    const ext = type.includes("ogg") ? "ogg" : type.includes("mp4") ? "m4a" : "webm";
    const blob = new Blob(rec.chunks, { type });
    if (blob.size) transcribe(blob, `recording.${ext}`, "recording", "recording");
  };
  rec.recorder.start(1000);
  rec.start = Date.now();
  $("rec-btn").classList.add("on");
  $("rec-label").textContent = "Recording";
  rec.timer = setInterval(() => {
    $("rec-time").textContent = `${fmtTime((Date.now() - rec.start) / 1000)} · click to stop`;
  }, 250);
  $("rec-time").textContent = "0:00 · click to stop";
}

// ---- Upload -------------------------------------------------------------
function handleFile(file) {
  if (file) transcribe(file, file.name, file.name);
}

$("file").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
$("rec-btn").addEventListener("click", toggleRecording);

// ---- History ------------------------------------------------------------
async function loadHistory() {
  state.history = await (await fetch("/api/transcripts")).json();
  renderHistory();
}

function renderHistory() {
  const q = $("filter").value.toLowerCase();
  const ul = $("history");
  ul.replaceChildren();
  for (const item of state.history.filter((i) => i.name.toLowerCase().includes(q))) {
    const li = document.createElement("li");
    li.dataset.name = item.name;
    li.classList.toggle("active", item.name === state.currentName);
    const name = document.createElement("div");
    name.className = "name";
    name.textContent = item.name;
    const meta = document.createElement("div");
    meta.className = "muted";
    meta.textContent = `${item.modified.replace("T", " ").slice(0, 16)} · ${(item.size / 1024).toFixed(1)} KB`;
    li.append(name, meta);
    li.addEventListener("click", async () => {
      const data = await (await fetch(`/api/transcripts/${encodeURIComponent(item.name)}`)).json();
      showTranscript(data.name, data.text, meta.textContent);
    });
    ul.appendChild(li);
  }
  if (!ul.children.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No transcripts yet.";
    ul.appendChild(li);
  }
}
$("filter").addEventListener("input", renderHistory);

// ---- Actions ------------------------------------------------------------
$("copy").addEventListener("click", () => copyText($("text").value));

$("download").addEventListener("click", () => {
  const blob = new Blob([$("text").value], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = state.currentName || "transcript.txt";
  a.click();
  URL.revokeObjectURL(a.href);
});

async function loadPrompts() {
  state.prompts = await (await fetch("/api/prompts")).json();
  const sel = $("prompt");
  sel.replaceChildren();
  for (const p of state.prompts) {
    const o = document.createElement("option");
    o.value = p.name;
    o.textContent = p.title;
    sel.appendChild(o);
  }
  $("copy-prompt").disabled = !state.prompts.length;
}

$("copy-prompt").addEventListener("click", () => {
  const p = state.prompts.find((x) => x.name === $("prompt").value);
  if (p) copyText(`${p.text}\n\nTranscript:\n${$("text").value}`);
});

pollStatus();
loadHistory();
loadPrompts();
