// SLVSH labeler: slice a game video into tricks and label them from the keyboard.
"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
const SPEEDS = [0.25, 0.5, 0.75, 1, 1.5, 2];

const state = {
  game: null,          // GET /api/games/<id> payload
  form: { round: 1, pos: 1, try_no: 1, seat: 1, role: "set" },
  inT: null, outT: null,
  editingId: null,
  selectedId: null,
  filter: "all",
  lastSaved: null,     // the last label payload, for "next in line" (P)
  autoTrick: "",       // trick text we filled in ourselves (safe to replace)
  speedIdx: 3,
};

// ---------------------------------------------------------------- helpers
async function api(method, path, body) {
  const r = await fetch(path, {
    method, headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status}`);
  return data;
}
const fmt = (t) => {
  if (t == null || Number.isNaN(t)) return "–";
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
};
const fps = () => (state.game && state.game.game.fps) || 29.97;
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let toastTimer;
function toast(msg) {
  const el = $("toast");
  el.textContent = msg; el.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (el.hidden = true), 1400);
}
const typing = () => {
  const el = document.activeElement;
  if (!el) return false;
  if (el.tagName === "INPUT") return !["checkbox", "radio", "button"].includes(el.type);
  return ["SELECT", "TEXTAREA"].includes(el.tagName);
};

// ---------------------------------------------------------------- videos & games
async function loadVideos(selectFile) {
  const vids = await api("GET", "/api/videos");
  const sel = $("videoSelect");
  sel.innerHTML = vids.length ? "" : `<option value="">No videos in the --videos folder</option>`;
  for (const v of vids) {
    const o = document.createElement("option");
    o.value = v.file; o.dataset.game = v.game_id ?? "";
    o.textContent = v.game_id ? `${v.title}  (${v.file})` : `${v.file}  (no game yet)`;
    sel.appendChild(o);
  }
  const want = selectFile || localStorage.getItem("slvsh.video");
  if (want && vids.some((v) => v.file === want)) sel.value = want;
  if (vids.length) await openVideo();
}

async function openVideo() {
  const sel = $("videoSelect");
  const file = sel.value;
  if (!file) return;
  localStorage.setItem("slvsh.video", file);
  const gid = sel.selectedOptions[0].dataset.game;
  if (!gid) {
    $("workspace").hidden = true; $("newGame").hidden = false;
    $("newGameFile").textContent = file;
    $("gameInfo").textContent = "";
    return;
  }
  $("newGame").hidden = true; $("workspace").hidden = false;
  if (!video.src.endsWith(`/video/${encodeURIComponent(file)}`)) video.src = `/video/${encodeURIComponent(file)}`;
  setGame(await api("GET", `/api/games/${gid}`));
  resetForm(true);
}

function setGame(g) {
  state.game = g;
  const p = g.participants;
  $("gameInfo").textContent = `${g.game.title} · ${p.map((x) => `${x.seat}: ${x.name}`).join(" · ")}`;
  $("cropInput").value = Math.round((g.game.crop_bottom || 0) * 100);
  drawCrop();
  // seat buttons
  $("fSeat").innerHTML = p.map((x) => `<button type="button" data-v="${x.seat}">${esc(x.name)} <kbd>${x.seat}</kbd></button>`).join("");
  $("trickList").innerHTML = g.tricks.map((t) => `<option value="${esc(t)}">`).join("");
  $("eventBtns").innerHTML = p.map((x) =>
    `<button type="button" data-kind="letter" data-seat="${x.seat}">Letter to ${esc(x.name)}</button>` +
    `<button type="button" data-kind="dogs_life" data-seat="${x.seat}" class="ghost">Dog's life: ${esc(x.name)}</button>`
  ).join("") + `<button type="button" data-kind="game_end" class="ghost">Game end</button>`;
  renderForm(); renderRows(); renderSegs(); renderEvents();
}

$("videoSelect").addEventListener("change", openVideo);
$("newGameForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  try {
    await api("POST", "/api/games", {
      video_file: $("videoSelect").value, title: f.title, skier1: f.skier1, skier2: f.skier2,
      youtube_id: f.youtube_id, fps: parseFloat(f.fps) || null, crop_bottom: (parseFloat(f.crop_bottom) || 0) / 100,
    });
    await loadVideos($("videoSelect").value);
  } catch (err) { alert(err.message); }
});
$("cropInput").addEventListener("change", async () => {
  const g = await api("PATCH", `/api/games/${state.game.game.id}`, { crop_bottom: (parseFloat($("cropInput").value) || 0) / 100 });
  setGame(g);
});
function drawCrop() {
  const crop = (state.game && state.game.game.crop_bottom) || 0;
  const band = $("cropBand");
  // The band sits over the picture, which is letterboxed inside the 16:9 stage.
  const st = video.getBoundingClientRect();
  const vw = video.videoWidth || 16, vh = video.videoHeight || 9;
  const scale = Math.min(st.width / vw, st.height / vh);
  const picH = vh * scale, top = (st.height - picH) / 2;
  band.style.height = `${picH * crop}px`;
  band.style.bottom = `${top}px`;
  band.hidden = !crop;
}
video.addEventListener("loadedmetadata", () => { drawCrop(); $("timeDur").textContent = "/ " + fmt(video.duration); renderSegs(); });
window.addEventListener("resize", drawCrop);

// ---------------------------------------------------------------- playback
function setSpeed(i) {
  state.speedIdx = Math.max(0, Math.min(SPEEDS.length - 1, i));
  video.playbackRate = SPEEDS[state.speedIdx];
  $("speed").textContent = `${SPEEDS[state.speedIdx]}×`;
}
function seek(t) { video.currentTime = Math.max(0, Math.min(video.duration || 0, t)); }
function togglePlay() { video.paused ? video.play() : video.pause(); }
$("playBtn").addEventListener("click", togglePlay);
video.addEventListener("play", () => ($("playBtn").textContent = "Pause"));
video.addEventListener("pause", () => ($("playBtn").textContent = "Play"));
function tick() {
  $("timeNow").textContent = fmt(video.currentTime);
  if (video.duration) $("playhead").style.left = `${(video.currentTime / video.duration) * 100}%`;
}
video.addEventListener("timeupdate", tick);
video.addEventListener("seeked", tick);
(function loop() { tick(); requestAnimationFrame(loop); })();

const scrub = $("scrub");
let dragging = false;
function scrubTo(e) {
  const r = scrub.getBoundingClientRect();
  if (video.duration) seek(((e.clientX - r.left) / r.width) * video.duration);
}
scrub.addEventListener("pointerdown", (e) => { dragging = true; scrub.setPointerCapture(e.pointerId); scrubTo(e); });
scrub.addEventListener("pointermove", (e) => dragging && scrubTo(e));
scrub.addEventListener("pointerup", () => (dragging = false));

function renderMarks() {
  $("inT").textContent = fmt(state.inT);
  $("outT").textContent = fmt(state.outT);
  const r = $("markRange");
  if (state.inT == null || !video.duration) { r.hidden = true; return; }
  const a = state.inT, b = state.outT ?? video.currentTime;
  r.hidden = false;
  r.style.left = `${(Math.min(a, b) / video.duration) * 100}%`;
  r.style.width = `${(Math.abs(b - a) / video.duration) * 100}%`;
}

function renderSegs() {
  const box = $("segs");
  if (!state.game || !video.duration) { box.innerHTML = ""; return; }
  box.innerHTML = state.game.rows.map((r) =>
    `<div class="seg ${r.result} ${r.id === state.selectedId ? "sel" : ""}" data-id="${r.id}" title="Rd ${r.round}.${r.pos} ${esc(r.skier)}: ${esc(r.performed || r.intended)}"
      style="left:${(r.t_start / video.duration) * 100}%;width:${((r.t_end - r.t_start) / video.duration) * 100}%"></div>`
  ).join("");
}

// ---------------------------------------------------------------- the form
function setTrickText(text, auto) {
  $("fTrick").value = text;
  state.autoTrick = auto ? text : "";
  parseTrick();
}
function setTrickForPosition() {
  // A match/revenge copies what was set at this round and position.
  const st = state.game && state.game.set_tricks[state.form.round];
  const intended = st && st[state.form.pos];
  const cur = $("fTrick").value;
  if (state.form.role !== "set" && intended && (!cur || cur === state.autoTrick)) setTrickText(intended, true);
  else if (state.form.role === "set" && cur && cur === state.autoTrick) setTrickText("", false);
  $("setHint").textContent = intended ? `Set at round ${state.form.round}, position ${state.form.pos}: ${intended}` : "";
}
function renderForm() {
  const f = state.form;
  $("fRound").value = f.round; $("fPos").value = f.pos; $("fTry").value = f.try_no;
  for (const b of $("fSeat").children) b.classList.toggle("on", +b.dataset.v === f.seat);
  for (const b of $("fRole").children) b.classList.toggle("on", b.dataset.v === f.role);
  $("formTitle").textContent = state.editingId ? `Editing #${state.editingId}` : "New label";
  $("cancelEdit").hidden = !state.editingId;
  renderMarks();
}
function resetForm(keepPlace) {
  state.editingId = null; state.inT = null; state.outT = null;
  if (!keepPlace) state.form = { round: 1, pos: 1, try_no: 1, seat: 1, role: "set" };
  $("fPerformed").value = ""; $("fNotes").value = ""; $("formError").textContent = "";
  setTrickText("", false);
  setTrickForPosition();
  renderForm();
}
$("fSeat").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { state.form.seat = +b.dataset.v; renderForm(); } });
$("fRole").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setRole(b.dataset.v); });
function setRole(role) { state.form.role = role; setTrickForPosition(); renderForm(); }
for (const [id, key] of [["fRound", "round"], ["fPos", "pos"], ["fTry", "try_no"]]) {
  $(id).addEventListener("change", () => { state.form[key] = Math.max(1, parseInt($(id).value) || 1); setTrickForPosition(); renderForm(); });
}
$("cancelEdit").addEventListener("click", () => resetForm(true));

let parseTimer;
$("fTrick").addEventListener("input", () => { state.autoTrick = ""; clearTimeout(parseTimer); parseTimer = setTimeout(parseTrick, 150); });
async function parseTrick() {
  const text = $("fTrick").value.trim();
  if (!text) { fillComps(null); return; }
  fillComps(await api("POST", "/api/parse", { text }));
}
function fillComps(p) {
  $("cName").value = p ? p.name : "";
  $("cFeature").value = p?.feature_type ?? "";
  $("cTakeoff").value = p?.takeoff ?? "";
  $("cDirection").value = p?.direction ?? "";
  $("cSpin").value = p?.spin_degrees ?? "";
  $("cAxis").value = p?.axis ?? "";
  $("cInv").value = p?.inversions ?? "";
  $("cGrabs").value = p ? p.grabs.map((g) => (g.hand ? `${g.hand} ${g.grab}` : g.grab)).join("; ") : "";
  $("cMods").value = p ? p.modifiers.map((m) => m.modifier).join(", ") : "";
  $("unplaced").textContent = p && p.unplaced.length ? `Not understood: ${p.unplaced.join(" ")} (kept in the name; set components by hand)` : "";
  state.parsedNotes = p?.notes ?? null;
  state.parsedStatus = p?.definition_status ?? "raw";
}
function trickFromForm() {
  const name = $("cName").value.trim() || $("fTrick").value.trim();
  if (!name) return null;
  const num = (v) => (v === "" ? null : Number(v));
  const grabs = $("cGrabs").value.split(";").map((s) => s.trim()).filter(Boolean).map((s) => {
    const m = s.match(/^(lead|trail|same|opposite)\s+(.+)$/i);
    return m ? { hand: m[1].toLowerCase(), grab: m[2] } : { hand: null, grab: s };
  });
  const modifiers = $("cMods").value.split(",").map((s) => s.trim()).filter(Boolean).map((m) => ({ modifier: m }));
  const t = {
    name, feature_type: $("cFeature").value || null, takeoff: $("cTakeoff").value || null,
    direction: $("cDirection").value || null, spin_degrees: num($("cSpin").value), axis: $("cAxis").value.trim() || null,
    inversions: num($("cInv").value), grabs, modifiers, notes: state.parsedNotes,
  };
  const any = ["feature_type", "takeoff", "direction", "spin_degrees", "axis", "inversions"].some((k) => t[k] != null);
  t.definition_status = any || grabs.length || modifiers.length ? "partial" : "raw";
  return t;
}

async function save(result) {
  $("formError").textContent = "";
  if (state.inT == null || state.outT == null) { $("formError").textContent = "Mark in (I) and out (O) first."; return; }
  const trick = trickFromForm();
  if (!trick) { $("formError").textContent = "Type the trick (T)."; $("fTrick").focus(); return; }
  let performed = null;
  const ptext = $("fPerformed").value.trim();
  if (ptext) { const p = await api("POST", "/api/parse", { text: ptext }); performed = { ...p, name: p.name || ptext }; }
  const f = state.form;
  const body = {
    id: state.editingId, game_id: state.game.game.id, round: f.round, pos: f.pos, try_no: f.try_no,
    seat: f.seat, role: f.role, trick, performed, result,
    t_start: Math.min(state.inT, state.outT), t_end: Math.max(state.inT, state.outT), notes: $("fNotes").value || null,
  };
  try {
    const g = await api("POST", "/api/labels", body);
    state.lastSaved = body;
    state.selectedId = g.id;
    if (g.warnings && g.warnings.length) $("formError").textContent = g.warnings.join(" ");
    toast(`Saved round ${f.round}.${f.pos} ${result}`);
    const wasEditing = !!state.editingId;
    setGame(g);
    if (!wasEditing) advance(body);
    else resetForm(true);
  } catch (err) { $("formError").textContent = err.message; }
}
function advance(saved) {
  // Typical flow: set -> other skier's match on the same trick -> next round.
  const f = state.form;
  const other = state.game.participants.find((p) => p.seat !== saved.seat)?.seat ?? saved.seat;
  const line = state.game.set_tricks[saved.round] || {};
  if (saved.role === "set") {
    // The matcher starts at the first trick of the line they haven't done yet.
    const done = new Set(state.game.rows.filter((r) => r.round === saved.round && r.seat === other && r.role === "match").map((r) => r.pos));
    const firstOpen = Object.keys(line).map(Number).sort((a, b) => a - b).find((p) => !done.has(p)) ?? saved.pos;
    Object.assign(f, { round: saved.round, pos: firstOpen, seat: other, role: "match", try_no: 1 });
  } else if (saved.result === "accepted" && line[saved.pos + 1]) {
    Object.assign(f, { pos: saved.pos + 1 });            // keep going through the line
  } else {
    Object.assign(f, { round: saved.round + 1, pos: 1, role: "set", try_no: 1,
                       seat: state.game.participants.find((p) => p.name === setterName(saved.round))?.seat ?? saved.seat });
  }
  state.editingId = null; state.inT = null; state.outT = null;
  $("fPerformed").value = ""; $("fNotes").value = "";
  setTrickText("", false);
  setTrickForPosition();
  renderForm();
}
function setterName(round) {
  const r = state.game.rows.find((x) => x.round === round && x.role === "set");
  return r && r.skier;
}
function nextInLine() {
  // P: the next trick of the same line, same skier and role as the last save.
  const s = state.lastSaved;
  if (s) Object.assign(state.form, { round: s.round, pos: s.pos + 1, seat: s.seat, role: s.role, try_no: s.try_no });
  else state.form.pos += 1;
  state.inT = null; state.outT = null;
  setTrickText("", false);
  setTrickForPosition(); renderForm();
}
function nextRound() {
  Object.assign(state.form, { round: state.form.round + 1, pos: 1, role: "set", try_no: 1 });
  state.inT = null; state.outT = null;
  setTrickText("", false);
  setTrickForPosition(); renderForm();
}
$("saveAccept").addEventListener("click", () => save("accepted"));
$("saveReject").addEventListener("click", () => save("rejected"));

// ---------------------------------------------------------------- rows
function visibleRows() {
  const rows = state.game ? state.game.rows : [];
  if (state.filter === "review") return rows.filter((r) => r.result === "accepted" && r.review_status !== "reviewed");
  if (state.filter === "train") return rows.filter((r) => r.training_ok);
  return rows;
}
function renderRows() {
  const rows = visibleRows();
  const all = state.game.rows;
  $("rowCount").textContent = `${all.length} total · ${all.filter((r) => r.review_status === "reviewed").length} reviewed · ${all.filter((r) => r.training_ok).length} for training`;
  $("rows").innerHTML = rows.map((r) => {
    const diff = r.performed && r.intended && r.performed !== r.intended;
    const tf = r.export_reason ? `<span class="tf-no" title="TrickFinder can't use this label yet">${esc(r.export_reason)}</span>`
      : `<span class="tf-ok">ok${r.clip_file ? " · clip cut" : ""}</span>`;
    return `<tr data-id="${r.id}" class="${r.id === state.selectedId ? "sel" : ""}">
      <td class="num">${r.round}</td><td class="num">${r.pos}</td><td>${esc(r.skier)}</td><td>${r.role}${r.try_no > 1 ? ` (try ${r.try_no})` : ""}</td>
      <td>${esc(r.intended)}</td><td class="${diff ? "diff" : ""}">${r.performed ? esc(r.performed) : '<span class="muted">unknown</span>'}</td>
      <td><span class="pill ${r.result}">${r.result}</span></td>
      <td class="num">${fmt(r.t_start)}</td><td class="num">${fmt(r.t_end)}</td>
      <td><input type="checkbox" data-act="review" ${r.review_status === "reviewed" ? "checked" : ""}></td>
      <td><input type="checkbox" data-act="train" ${r.training_ok ? "checked" : ""} ${r.result !== "accepted" ? "disabled title='only accepted tricks'" : ""}></td>
      <td class="small">${tf}</td>
      <td><button type="button" class="ghost small" data-act="del">Delete</button></td></tr>`;
  }).join("");
}
$("rows").addEventListener("click", async (e) => {
  const tr = e.target.closest("tr"); if (!tr) return;
  const id = +tr.dataset.id;
  const act = e.target.dataset.act;
  try {
    if (act === "review") setGame(await api("PATCH", `/api/labels/${id}`, { review_status: e.target.checked ? "reviewed" : "unreviewed" }));
    else if (act === "train") setGame(await api("PATCH", `/api/labels/${id}`, { training_ok: e.target.checked ? 1 : 0, ...(e.target.checked ? { review_status: "reviewed" } : {}) }));
    else if (act === "del") { if (confirm("Delete this label?")) { setGame(await api("DELETE", `/api/labels/${id}`)); resetForm(true); } }
    else editRow(id);
  } catch (err) { alert(err.message); }
});
function editRow(id) {
  const r = state.game.rows.find((x) => x.id === id); if (!r) return;
  state.selectedId = id; state.editingId = id;
  Object.assign(state.form, { round: r.round, pos: r.pos, seat: r.seat, role: r.role, try_no: r.try_no });
  state.inT = r.t_start; state.outT = r.t_end;
  setTrickText(r.intended || r.performed || "", false);
  $("fPerformed").value = r.performed && r.performed !== r.intended ? r.performed : "";
  $("fNotes").value = r.notes || "";
  seek(r.t_start);
  renderForm(); renderRows(); renderSegs();
}
$("segs").addEventListener("pointerdown", (e) => { const s = e.target.closest(".seg"); if (s) { e.stopPropagation(); editRow(+s.dataset.id); } });
$("filter").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  state.filter = b.dataset.v;
  for (const x of $("filter").children) x.classList.toggle("on", x === b);
  renderRows();
});
$("reviewAllBtn").addEventListener("click", async () => {
  const rows = visibleRows().filter((r) => r.review_status !== "reviewed");
  if (!rows.length || !confirm(`Mark ${rows.length} shown rows as reviewed?`)) return;
  let g; for (const r of rows) g = await api("PATCH", `/api/labels/${r.id}`, { review_status: "reviewed" });
  setGame(g);
});
$("cutBtn").addEventListener("click", async () => {
  $("trainMsg").textContent = "Cutting clips…";
  try {
    const r = await api("POST", "/api/cut", { game_id: state.game.game.id });
    $("trainMsg").textContent = `Cut ${r.cut} clip(s) into ${r.folder}.` + (r.errors.length ? ` Errors: ${r.errors.join(" | ")}` : "");
    setGame(r);
  } catch (err) { $("trainMsg").textContent = err.message; }
});
$("exportBtn").addEventListener("click", async () => {
  try {
    const r = await api("POST", "/api/export");
    const sk = Object.entries(r.skipped).map(([k, v]) => `${v} ${k}`).join("; ");
    $("trainMsg").textContent = `Wrote ${r.written} row(s) to ${r.path}.` + (sk ? ` Skipped: ${sk}.` : "");
  } catch (err) { $("trainMsg").textContent = err.message; }
});

// ---------------------------------------------------------------- events
function renderEvents() {
  const name = (sid) => state.game.participants.find((p) => p.skier_id === sid)?.name ?? "";
  const label = { letter: "Letter", letter_removed: "Letter back", dogs_life: "Dog's life", game_end: "Game end", other: "Other" };
  const p = state.game.participants;
  $("events").innerHTML = state.game.events.map((e) =>
    `<li><span class="num">${fmt(e.t)}</span><b>${label[e.kind]}</b><span>${esc(name(e.skier_id))}</span>
     <span class="muted num">${p[0]?.name ?? ""} ${e.letters_seat1 ?? "?"} · ${p[1]?.name ?? ""} ${e.letters_seat2 ?? "?"}</span>
     <button type="button" class="ghost small" data-del="${e.id}">Delete</button></li>`).join("") ||
    `<li class="muted">None yet. Letters are optional; they power the comeback and closeness stats.</li>`;
}
$("eventBtns").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  const kind = b.dataset.kind, seat = b.dataset.seat ? +b.dataset.seat : null;
  const last = state.game.events[state.game.events.length - 1];
  let l1 = last?.letters_seat1 ?? 0, l2 = last?.letters_seat2 ?? 0;
  if (kind === "letter") seat === 1 ? l1++ : l2++;
  setGame(await api("POST", "/api/events", { game_id: state.game.game.id, kind, seat, t: video.currentTime,
    letters_seat1: l1, letters_seat2: l2, attempt_id: null }));
});
$("events").addEventListener("click", async (e) => {
  const id = e.target.dataset.del; if (id) setGame(await api("DELETE", `/api/events/${id}`));
});

// ---------------------------------------------------------------- keys
$("helpBtn").addEventListener("click", () => $("help").showModal());
document.addEventListener("keydown", (e) => {
  if (!state.game || $("help").open) return;
  if (typing()) {
    if (document.activeElement.closest("#newGameForm")) return;
    if (e.key === "Escape" || e.key === "Enter") {
      e.preventDefault(); document.activeElement.blur();
    }
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  const step = (n) => { video.pause(); seek(video.currentTime + n / fps()); };
  const handled = {
    " ": togglePlay,
    ",": () => step(e.shiftKey ? -10 : -1), "<": () => step(-10),
    ".": () => step(e.shiftKey ? 10 : 1), ">": () => step(10),
    arrowleft: () => seek(video.currentTime - 2), arrowright: () => seek(video.currentTime + 2),
    "[": () => setSpeed(state.speedIdx - 1), "]": () => setSpeed(state.speedIdx + 1),
    i: () => { state.inT = video.currentTime; if (state.outT != null && state.outT <= state.inT) state.outT = null; renderMarks(); toast(`In ${fmt(state.inT)}`); },
    o: () => { state.outT = video.currentTime; renderMarks(); toast(`Out ${fmt(state.outT)}`); },
    1: () => { state.form.seat = 1; renderForm(); }, 2: () => { state.form.seat = 2; renderForm(); },
    s: () => setRole("set"), m: () => setRole("match"), r: () => setRole("revenge"),
    t: () => $("fTrick").focus(),
    a: () => save("accepted"), x: () => save("rejected"),
    p: nextInLine, n: nextRound,
    j: () => jumpRow(-1), l: () => jumpRow(1),
  }[k];
  if (handled) { e.preventDefault(); handled(); }
});
video.addEventListener("timeupdate", () => { if (state.inT != null && state.outT == null) renderMarks(); });
function jumpRow(dir) {
  const rows = [...state.game.rows].sort((a, b) => a.t_start - b.t_start);
  const t = video.currentTime + (dir > 0 ? 0.05 : -0.05);
  const r = dir > 0 ? rows.find((x) => x.t_start > t) : rows.reverse().find((x) => x.t_start < t);
  if (r) editRow(r.id);
}

setSpeed(3);
loadVideos().catch((err) => alert(err.message));
