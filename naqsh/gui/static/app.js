// Naqsh Khwan OCR — proofreading editor. Offline, no external libraries.
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path, body) => {
  const r = await fetch("/api/" + path, body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
};
function toast(msg, kind = "", ms = 3200) {
  const el = document.createElement("div");
  el.className = "toast " + kind; el.textContent = msg;
  $("#toasts").appendChild(el);
  setTimeout(() => { el.style.opacity = 0; setTimeout(() => el.remove(), 250); }, ms);
}
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem("naqsh_" + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("naqsh_" + k, JSON.stringify(v)); } catch {} } };

const S = { state: null, page: null, lines: [], layout: null, pageW: 0, pageH: 0,
  sel: null, multi: new Set(), zoom: 0.72, mode: "select", ops: [], poll: null, onlySus: false };

// ---------------------------------------------------------------- state / header
// Engine select: availability always reflected; the chosen value is taken from the server only once
let engineSynced = false;
function syncEngineSelect() {
  const en = S.state?.engines || {}, sel = $("#ocr-engine");
  let fellBack = false;
  ["easyocr", "tesseract"].forEach(name => {
    const opt = sel.querySelector('option[value="' + name + '"]');
    if (!opt) return;
    opt.disabled = en[name] === false;
    if (en[name] === false && sel.value === name) { sel.value = "own"; fellBack = true; }
  });
  // the Nastaliq fine-tune is a different model from Tesseract's own urd: say so
  const tess = sel.querySelector('option[value="tesseract"]');
  if (tess && en.tesseract !== false) {
    tess.textContent = t(S.state?.tess_nastaliq ? "engine_tess_nast" : "engine_tess");
  }
  if (!fellBack && !engineSynced && en.current) { sel.value = en.current; engineSynced = true; }
}
async function refresh() {
  S.state = await api("state");
  const b = S.state.brand;
  document.title = brandName(b) + " — OCR";
  $("#brand").textContent = brandName(b);
  const m = S.state.model, mi = $("#modelinfo");
  mi.className = "badge" + (m.status === "ok" ? "" : " bad");
  mi.innerHTML = `<span class="dot"></span><span>${m.status === "ok" ? t("model_ok") + esc((m.version || "").replace(/^naqsh-?/, "")) : t("model_missing_short")}</span>`;
  const p = S.state.project;
  $("#projpath").textContent = p ? p.path : "";
  syncEngineSelect();
  renderPages();
  const q = S.state.queue, running = q.running;
  $("#btn-pause").disabled = !running; $("#btn-ocr").disabled = running;
  $("#progwrap").classList.toggle("on", running);
  if (running) showProgress(q.log);
  if (m.status !== "ok") showModelMissing();
  else if ($("#modal").dataset.kind === "model") closeModal();
  if (!p) showWelcome();
  return S.state;
}
function showProgress(log) {
  const last = [...log].reverse().find(d => d.total) || log[log.length - 1] || {};
  if (last.total) {
    $("#progbar>i").style.width = (100 * (last.index + 1) / last.total) + "%";
    $("#progtext").textContent = t("prog_page", last.index + 1, last.total);
  } else $("#progtext").textContent = t("prog_start");
}
function renderPages() {
  const ol = $("#pagelist"); ol.innerHTML = "";
  const pages = S.state.project?.pages || [];
  $("#cnt-pages").textContent = pages.length;
  const label = { done: t("st_done"), error: t("st_error"), pending: t("st_pending"), running: t("st_running") };
  for (const pg of pages) {
    const li = document.createElement("li");
    li.dataset.id = pg.id; if (S.page === pg.id) li.classList.add("cur");
    li.innerHTML = `<span class="pg-dot ${pg.status}" title="${label[pg.status] || pg.status}"></span>
      <span class="pg-name">${esc(pg.label)}</span>${pg.corrections ? `<span class="pg-corr">✎${pg.corrections}</span>` : ""}${pg.lines ? `<span class="pg-corr" title="${t("tt_verified_pg")}">✓${pg.verified}/${pg.lines}</span>` : ""}`;
    li.onclick = () => openPage(pg.id);
    ol.appendChild(li);
  }
}

// ---------------------------------------------------------------- page / lines
async function openPage(id, lineId) {
  S.page = id; S.sel = null; S.multi.clear(); S.ops = [];
  renderPages();
  const d = await api(`page/${id}/lines`);
  S.lines = d.lines; S.layout = d.layout; S.pageW = d.width; S.pageH = d.height;
  const pg = (S.state.project.pages.find(p => p.id === id) || {});
  $("#pagetitle").textContent = pg.label || "";
  const ex = d.existing_text_layer;
  await loadImage();
  renderLines(ex);
  updateVerifyStat();
  drawOverlay();
  if (lineId) select(lineId, true);
}
function loadImage(ops) {
  return new Promise(res => {
    const img = $("#scanimg");
    img.onload = () => { applyZoom(); drawOverlay(); res(); };
    img.onerror = () => res();
    img.src = `/api/page/${S.page}/image` + (ops ? `?ops=${encodeURIComponent(JSON.stringify(ops))}` : "") + `#${Date.now()}`;
  });
}
function applyZoom() {
  const img = $("#scanimg");
  $("#scan").style.transform = `scale(${S.zoom})`;
  $("#scan").style.width = img.naturalWidth + "px";
  $("#scan").style.height = img.naturalHeight + "px";
}
function fitZoom() {
  const img = $("#scanimg"), wrap = $("#scanwrap");
  if (img.naturalWidth) { S.zoom = Math.max(0.15, (wrap.clientWidth - 30) / img.naturalWidth); applyZoom(); }
}
const KIND_KEYS = ["heading", "verse", "running_header", "running_footer", "page_number", "footnote", "margin_note", "table_cell"];
function kindLabel(k) { return KIND_KEYS.includes(k) ? t("kind_" + k) : ""; }
function confColor(c) { return c >= 0.9 ? "var(--good)" : c >= 0.75 ? "var(--warn)" : "var(--bad)"; }
function lowSpans(l) {
  const low = new Set(l.low_conf_chars || []);
  if (!low.size || l.corrected) return esc(l.prediction || l.text);
  const sweep = [...(l.raw_sweep || "")], logical = [...(l.prediction || "")];
  const used = Array(logical.length).fill(false), mark = Array(logical.length).fill(false);
  sweep.forEach((ch, k) => { if (!low.has(k)) return;
    for (let i = 0; i < logical.length; i++) if (!used[i] && logical[i] === ch) { used[i] = mark[i] = true; break; } });
  return logical.map((c, i) => mark[i] ? `<span class="low">${esc(c)}</span>` : esc(c)).join("");
}
function renderLines(ex) {
  const box = $("#lines"); box.innerHTML = "";
  if (ex && ex.used_as_ocr) {
    const n = document.createElement("div"); n.className = "notice";
    n.textContent = t("ex_used");
    box.appendChild(n);
  } else if (ex && ex.chars) {
    const n = document.createElement("div"); n.className = "notice";
    n.innerHTML = t("ex_layer", ex.chars) + (ex.looks_unicode_urdu_arabic ? "" : t("ex_not_unicode")) + t("ex_tail");
    box.appendChild(n);
  }
  if (!S.lines.length) {
    box.insertAdjacentHTML("beforeend", `<div class="empty"><div class="big">${t("no_ocr_yet")}</div>
      <button class="primary" onclick="startOcr()">${t("start_ocr_btn")}</button></div>`); return;
  }
  for (const l of S.lines) {
    const hide = S.onlySus && !(l.suspicious && !l.corrected);
    const div = document.createElement("div");
    div.className = "line " + l.kind + (l.corrected ? " corrected" : "") + (l.verified ? " verified" : "") + (hide ? " hidden" : "");
    div.id = "L_" + l.id;
    const exact = l.source === "pdf-text";
    const conf = exact ? 100 : Math.round((l.conf || 0) * 100);
    const kl = kindLabel(l.kind);
    div.innerHTML = `<div class="no">${l.order}</div>
      <input value="${esc(l.text)}" dir="rtl" lang="ur" spellcheck="false">
      <div class="meta">
        ${kl ? `<span class="kind ${l.kind}">${kl}</span>` : ""}
        <span class="conf-meter" title="${exact ? t("pdf_exact") : t("conf_title", conf)}"><i style="width:${conf}%;background:${exact ? "var(--good)" : confColor(l.conf || 0)}"></i></span>
        <span class="pred" title="${t("orig_pred")}">${lowSpans(l)}</span>
        <div class="row-actions">
          <button class="verify ${l.verified ? "on" : ""}" title="${t("tt_verify")}">✔</button>
          <button class="train ${l.add_to_training ? "on" : ""}" title="${t("tt_train")}">${l.add_to_training ? "★" : "☆"}</button>
          <button class="undo" title="${t("tt_undo")}">↶</button>
          <button class="hist" title="${t("tt_hist")}">⏱</button>
          <button class="up" title="${t("tt_up")}">▲</button><button class="down" title="${t("tt_down")}">▼</button>
          <button class="del" title="${t("tt_del")}">✕</button>
        </div>
      </div>`;
    const inp = $("input", div);
    inp.style.fontSize = $("#fontsize").value + "px";
    inp.onfocus = () => select(l.id, false);
    inp.onblur = () => save(l, inp, div);
    inp.onkeydown = e => {
      if (e.key === "Enter" && e.ctrlKey) { e.preventDefault(); save(l, inp, div); toggleVerify(l, div, true).catch(er => toast(er.message, "err")); moveSel(1); }
      else if (e.key === "Enter") { e.preventDefault(); save(l, inp, div); moveSel(1); }
      else if (e.ctrlKey && (e.key === "z" || e.key === "Z") && !e.shiftKey) { e.preventDefault(); undo(l, inp, div); }
      else if ((e.ctrlKey || e.altKey) && e.key === "ArrowDown") { e.preventDefault(); save(l, inp, div); moveSel(1); }
      else if ((e.ctrlKey || e.altKey) && e.key === "ArrowUp") { e.preventDefault(); save(l, inp, div); moveSel(-1); }
    };
    $(".verify", div).onclick = () => toggleVerify(l, div).catch(er => toast(er.message, "err"));
    $(".train", div).onclick = () => toggleTrain(l, div);
    $(".undo", div).onclick = () => undo(l, inp, div);
    $(".hist", div).onclick = () => history(l);
    $(".up", div).onclick = () => reorder(l.id, -1);
    $(".down", div).onclick = () => reorder(l.id, 1);
    $(".del", div).onclick = () => layoutAction({ action: "delete", line_id: l.id });
    box.appendChild(div);
  }
}
async function save(l, inp, div) {
  const v = inp.value;
  if (v === l.text) return;
  const wasCorrected = l.corrected;
  flashSaving();
  await api(`page/${S.page}/line/${l.id}`, { text: v, old: wasCorrected ? l.text : null, add_to_training: l.add_to_training });
  l.text = v; l.corrected = v !== l.prediction;
  div.classList.toggle("corrected", l.corrected);
  flashSaved();
}
async function toggleTrain(l, div) {
  l.add_to_training = !l.add_to_training;
  await api(`page/${S.page}/line/${l.id}/train`, { add_to_training: l.add_to_training });
  const b = $(".train", div); b.textContent = l.add_to_training ? "★" : "☆"; b.classList.toggle("on", l.add_to_training);
}
async function undo(l, inp, div) {
  const r = await api(`page/${S.page}/line/${l.id}/undo`, {});
  const v = r.text ?? l.prediction; inp.value = v; l.text = v;
  l.corrected = r.text != null && v !== l.prediction;
  div.classList.toggle("corrected", l.corrected);
  toast(t("undone"), "", 1400);
}
async function history(l) {
  const h = await api(`page/${S.page}/line/${l.id}/history`);
  modal(`<h3>${t("hist_title", l.order)}</h3>
    <p class="small muted">${t("orig_pred_colon")}</p><p class="rtl">${esc(l.prediction)}</p>
    <ol class="rtl" style="font-size:1.05em">${h.map(x => `<li><span class="small muted" style="direction:ltr">${esc(x.at)}</span><br>${esc(x.old ?? t("pred_paren"))} <span class="muted">←</span> ${esc(x.new)}</li>`).join("") || `<li class='muted'>${t("no_changes")}</li>`}</ol>
    <div class="actions"><button onclick="closeModal()">${t("close")}</button></div>`);
}
function select(id, scroll) {
  S.sel = id;
  $$(".line").forEach(d => d.classList.toggle("sel", d.id === "L_" + id));
  $$("#overlay polygon").forEach(p => p.classList.toggle("sel", p.dataset.id === id));
  const poly = $(`#overlay polygon[data-id="${id}"]`), wrap = $("#scanwrap");
  if (poly) { const bb = poly.getBBox();
    if (bb.y * S.zoom < wrap.scrollTop || (bb.y + bb.height) * S.zoom > wrap.scrollTop + wrap.clientHeight)
      wrap.scrollTop = bb.y * S.zoom - wrap.clientHeight / 3; }
  if (scroll) { const d = $("#L_" + id); if (d) { d.scrollIntoView({ block: "center" }); $("input", d)?.focus(); } }
}
function moveSel(delta) {
  const vis = S.lines.filter(l => !(S.onlySus && !(l.suspicious && !l.corrected)));
  const i = vis.findIndex(l => l.id === S.sel);
  const n = vis[i + delta]; if (n) select(n.id, true);
}
// ---------------------------------------------------------------- verification (human check)
async function toggleVerify(l, div, on = !l.verified) {
  const r = await api(`page/${S.page}/verify`, { line_id: l.id, on });
  l.verified = on;
  div.classList.toggle("verified", on);
  $(".verify", div).classList.toggle("on", on);
  setPageProgress(r);
  updateVerifyStat();
}
async function verifyPage() {
  const r = await api(`page/${S.page}/verify`, { all: true, on: true });
  S.lines.forEach(l => { l.verified = true; });
  renderLines();
  drawOverlay();
  setPageProgress(r);
  updateVerifyStat();
  toast(t("verify_done"), "ok");
}
function setPageProgress(r) {
  const pg = (S.state?.project?.pages || []).find(p => p.id === S.page);
  if (pg) { pg.verified = r.verified; pg.lines = r.lines; }
  renderPages();
}
function updateVerifyStat() {
  const v = S.lines.filter(l => l.verified).length;
  $("#verify-stat").textContent = S.lines.length ? t("verify_stat", v, S.lines.length) : "";
}
async function nextUnverified() {
  // next unchecked line on this page, else the next page that still has unchecked lines
  const after = S.lines.findIndex(l => l.id === S.sel);
  const here = S.lines.find((l, i) => i > after && !l.verified);
  if (here) return select(here.id, true);
  const pages = S.state?.project?.pages || [];
  const i = pages.findIndex(p => p.id === S.page);
  const next = pages.slice(i + 1).concat(pages.slice(0, i + 1)).find(p => p.lines && p.verified < p.lines);
  if (!next) return toast(t("no_unverified"), "ok");
  await openPage(next.id);
  const first = S.lines.find(l => !l.verified);
  if (first) select(first.id, true);
}

async function nextSuspicious() {
  // next low-confidence, uncorrected line on this page, else jump to the first on another page
  const after = S.lines.findIndex(l => l.id === S.sel);
  const here = S.lines.find((l, i) => i > after && l.suspicious && !l.corrected);
  if (here) return select(here.id, true);
  const list = await api("suspicious");
  const next = list.find(s => s.page_id !== S.page) || list[0];
  if (!next) return toast(t("no_susp_left"), "ok");
  await openPage(next.page_id, next.line_id);
}

// ---------------------------------------------------------------- overlay + layout tools
function drawOverlay() {
  const svg = $("#overlay"), img = $("#scanimg");
  if (!img.naturalWidth) return;
  const k = img.naturalWidth / (S.pageW || img.naturalWidth);
  svg.setAttribute("viewBox", `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
  svg.innerHTML = "";
  const showNo = store.get("order", true);
  for (const l of S.lines) {
    const pg = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    pg.setAttribute("points", (l.polygon || []).map(([x, y]) => `${x * k},${y * k}`).join(" "));
    pg.dataset.id = l.id;
    if (l.suspicious && !l.corrected) pg.classList.add("sus");
    if (S.multi.has(l.id)) pg.classList.add("multi");
    pg.addEventListener("click", e => polyClick(e, l, k));
    svg.appendChild(pg);
    if (showNo) { const tx = document.createElementNS("http://www.w3.org/2000/svg", "text");
      tx.setAttribute("x", l.bbox[2] * k + 3); tx.setAttribute("y", l.bbox[1] * k + 20); tx.textContent = l.order; svg.appendChild(tx); }
  }
  if (S.sel) select(S.sel, false);
}
function svgPoint(e) {
  const r = $("#overlay").getBoundingClientRect(), img = $("#scanimg");
  return [(e.clientX - r.left) / r.width * img.naturalWidth, (e.clientY - r.top) / r.height * img.naturalHeight];
}
function polyClick(e, l, k) {
  if (S.mode === "split") { const [x] = svgPoint(e); return layoutAction({ action: "split", line_id: l.id, x: Math.round(x / k) }); }
  if (e.ctrlKey || e.metaKey) { S.multi.has(l.id) ? S.multi.delete(l.id) : S.multi.add(l.id); return drawOverlay(); }
  select(l.id, true);
}
let drag = null;
$("#overlay").addEventListener("mousedown", e => {
  if (S.mode !== "draw") return;
  drag = { a: svgPoint(e) };
  const r = document.createElementNS("http://www.w3.org/2000/svg", "rect"); r.classList.add("draw");
  $("#overlay").appendChild(r); drag.r = r;
});
$("#overlay").addEventListener("mousemove", e => {
  if (!drag) return; const b = svgPoint(e), a = drag.a;
  drag.r.setAttribute("x", Math.min(a[0], b[0])); drag.r.setAttribute("y", Math.min(a[1], b[1]));
  drag.r.setAttribute("width", Math.abs(a[0] - b[0])); drag.r.setAttribute("height", Math.abs(a[1] - b[1])); drag.b = b;
});
$("#overlay").addEventListener("mouseup", () => {
  if (!drag || !drag.b) { drag = null; return; }
  const k = $("#scanimg").naturalWidth / (S.pageW || 1), [a, b] = [drag.a, drag.b]; drag = null;
  layoutAction({ action: "add", bbox: [Math.min(a[0], b[0]) / k, Math.min(a[1], b[1]) / k, Math.max(a[0], b[0]) / k, Math.max(a[1], b[1]) / k].map(Math.round) });
});
async function layoutAction(body) {
  if (!S.layout) return toast(t("need_ocr_first"), "warn");
  const r = await api(`page/${S.page}/layout`, body);
  S.layout = r.layout; S.lines = []; drawOverlay();
  modal(`<h3>${t("layout_saved")}</h3><p>${t("layout_saved_text")}</p>
    <div class="actions"><button class="primary" onclick="reocr()">${t("reocr_now")}</button><button onclick="closeModal();openPage(S_page())">${t("later")}</button></div>`);
}
function S_page() { return S.page; }
async function reorder(id, d) {
  const ids = S.lines.map(l => l.id), i = ids.indexOf(id), j = i + d;
  if (j < 0 || j >= ids.length) return;
  [ids[i], ids[j]] = [ids[j], ids[i]];
  await layoutAction({ action: "reorder", line_ids: ids });
}
async function reocr() {
  closeModal(); $("#lines").innerHTML = `<div class='empty'><div class='big'>${t("reocr_busy")}</div></div>`;
  await api(`page/${S.page}/reocr`, { engine: $("#ocr-engine").value }); startPolling(S.page);
}
window.reocr = reocr;
$("#btn-merge").onclick = () => S.multi.size > 1 ? layoutAction({ action: "merge", line_ids: [...S.multi] }) : toast(t("ctrl_select"), "warn");
$("#btn-reocr").onclick = () => S.page && reocr();
$$(".mode").forEach(b => b.onclick = () => { S.mode = b.dataset.mode; $$(".mode").forEach(x => x.classList.toggle("on", x === b)); });
$("#zoom-in").onclick = () => { S.zoom = Math.min(4, S.zoom * 1.2); applyZoom(); };
$("#zoom-out").onclick = () => { S.zoom = Math.max(0.12, S.zoom / 1.2); applyZoom(); };
$("#zoom-fit").onclick = fitZoom;
$("#scanwrap").addEventListener("wheel", e => { if (e.ctrlKey) { e.preventDefault(); S.zoom *= e.deltaY < 0 ? 1.1 : 1 / 1.1; applyZoom(); } }, { passive: false });
$("#btn-order").onclick = () => { store.set("order", !store.get("order", true)); drawOverlay(); };

// ---------------------------------------------------------------- preprocess
$("#btn-pre").onclick = () => {
  if (!S.page) return toast(t("open_page_first"), "warn");
  modal(`<h3>${t("pre_title")}</h3><p class="small muted">${t("pre_desc")}</p>
    <div class="chips">
      <button data-op='{"name":"rotate","params":{"angle":90}}'>⟲ 90°</button>
      <button data-op='{"name":"rotate","params":{"angle":-90}}'>⟳ 90°</button>
      <button data-op='{"name":"rotate","params":{"angle":0.4}}'>+0.4°</button>
      <button data-op='{"name":"rotate","params":{"angle":-0.4}}'>−0.4°</button>
      <button data-op='{"name":"deskew","params":{"auto":true,"angle":0}}'>${t("op_deskew")}</button>
      <button data-op='{"name":"contrast","params":{"mode":"clahe","clip":2}}'>${t("op_contrast")}</button>
      <button data-op='{"name":"denoise","params":{"min_area":6,"protect_px":25}}'>${t("op_denoise")}</button>
      <button data-op='{"name":"split_half","params":{"side":"right"}}'>${t("op_right")}</button>
      <button data-op='{"name":"split_half","params":{"side":"left"}}'>${t("op_left")}</button>
      <button data-op='{"name":"dewarp","params":{"strips":8}}'>dewarp</button>
    </div>
    <p class="small">${t("pre_seq")}<code id="opslist">—</code></p>
    <div class="actions"><button id="op-undo">${t("op_undo_last")}</button><button class="primary" id="op-apply">${t("op_apply")}</button><button onclick="closeModal();openPage(S_page())">${t("cancel")}</button></div>`);
  const show = () => { $("#opslist").textContent = S.ops.map(o => o.name).join(" → ") || "—"; loadImage(S.ops); };
  $$("#modalbox [data-op]").forEach(b => b.onclick = () => { S.ops.push(JSON.parse(b.dataset.op)); show(); });
  $("#op-undo").onclick = () => { S.ops.pop(); show(); };
  $("#op-apply").onclick = async () => { await api(`page/${S.page}/preprocess`, { ops: S.ops });
    closeModal(); toast(t("pre_saved"), "ok"); S.layout = null; reocr(); };
  show();
};

// ---------------------------------------------------------------- side tabs
$$(".tabs button").forEach(b => b.onclick = async () => {
  $$(".tabs button").forEach(x => x.classList.toggle("on", x === b));
  $$(".tab").forEach(tb => tb.classList.toggle("on", tb.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "susp") loadSuspicious();
  if (b.dataset.tab === "search") $("#q").focus();
});
async function loadSuspicious() {
  const list = await api("suspicious"); $("#cnt-susp").textContent = list.length;
  $("#susplist").innerHTML = list.map(s => `<div class="hit" data-p="${s.page_id}" data-l="${s.line_id}">
    <div class="where">${esc(s.label)} · <span class="conf">${Math.round((s.conf || 0) * 100)}%</span></div>
    <div class="txt">${esc(s.text)}</div></div>`).join("") || `<p class='muted small' style='padding:.5em'>${t("no_susp")}</p>`;
  $$("#susplist .hit").forEach(h => h.onclick = () => openPage(+h.dataset.p, h.dataset.l));
}
let qTimer;
// Whole-word search is the default: the server matches with naqsh.text.wordmatch, so
// «نماز» finds «نما ز» (a word the scan split) but never «نمازی».
async function runSearch() {
  const whole = $("#q-whole").checked;
  const r = await api("search?q=" + encodeURIComponent($("#q").value) + (whole ? "&exact=1" : ""));
  $("#results").innerHTML = r.map(s => `<div class="hit" data-p="${s.page_id}" data-l="${s.line_id}">
    <div class="where">${esc(s.label)}${s.conf != null ? ` · <span class="conf">${Math.round(s.conf * 100)}%</span>` : ""}</div>
    <div class="txt">${esc(s.text)}</div></div>`).join("") || `<p class='muted small' style='padding:.5em'>${t("nothing_found")}</p>`;
  $$("#results .hit").forEach(h => h.onclick = () => openPage(+h.dataset.p, h.dataset.l));
}
$("#q").oninput = () => { clearTimeout(qTimer); qTimer = setTimeout(() => runSearch(), 250); };
$("#q-whole").onchange = () => { if ($("#q").value.trim()) runSearch(); };

// ---------------------------------------------------------------- editor bar
$("#fontsize").oninput = e => { document.documentElement.style.setProperty("--fs-line", e.target.value + "px");
  $$(".line>input").forEach(i => i.style.fontSize = e.target.value + "px"); store.set("fs", e.target.value); };
$("#btn-onlysus").onclick = () => { S.onlySus = !S.onlySus; $("#btn-onlysus").classList.toggle("on", S.onlySus);
  renderLines(); drawOverlay(); };
$("#btn-next").onclick = nextSuspicious;
$("#btn-next-unv").onclick = () => nextUnverified().catch(e => toast(e.message, "err"));
$("#btn-verify-page").onclick = () => S.page && verifyPage().catch(e => toast(e.message, "err"));

// ---------------------------------------------------------------- top buttons
$("#btn-open").onclick = () => {
  modal(`<h3>${t("project_title")}</h3>
    <label>${t("folder_path")}</label><input type="text" id="pp" value="${esc(S.state.project?.path || "")}" placeholder="D:\\OCR\\meri-kitab">
    <label><input type="checkbox" id="pcreate" checked> ${t("create_if_missing")}</label>
    <div class="actions"><button class="primary" id="pgo">${t("open")}</button><button onclick="closeModal()">${t("cancel")}</button></div>`);
  $("#pp").focus();
  $("#pgo").onclick = async () => { try { await api("project/open", { path: $("#pp").value, create: $("#pcreate").checked });
    closeModal(); await refresh(); const f = S.state.project?.pages?.[0]; if (f) openPage(f.id); toast(t("project_opened"), "ok"); }
    catch (e) { toast(e.message, "err"); } };
};
$("#btn-import").onclick = () => {
  if (!S.state.project) return $("#btn-open").click();
  modal(`<h3>${t("import_title")}</h3><label>${t("import_path")}</label><input type="text" id="ip" placeholder="D:\\Books\\kitab.pdf">
    <label>${t("import_pages")}</label><input type="text" id="ipg">
    <div class="actions"><button class="primary" id="igo">${t("import_go")}</button><button onclick="closeModal()">${t("cancel")}</button></div>`);
  $("#ip").focus();
  $("#igo").onclick = async () => { try { const r = await api("import", { path: $("#ip").value, pages: $("#ipg").value });
    closeModal(); await refresh(); toast(t("import_done", r.added.length), "ok");
    const f = S.state.project.pages[0]; if (f && !S.page) openPage(f.id); } catch (e) { toast(e.message, "err"); } };
};
window.startOcr = async () => { try { await api("ocr/start", { engine: $("#ocr-engine").value }); startPolling(); toast(t("ocr_started"), "ok"); } catch (e) { toast(e.message, "err"); } };
$("#btn-ocr").onclick = window.startOcr;
$("#btn-pause").onclick = () => { api("ocr/pause", {}); toast(t("pause_toast"), "warn"); };
$("#btn-cancel").onclick = () => api("ocr/cancel", {});
function startPolling(reopen) {
  clearInterval(S.poll);
  S.poll = setInterval(async () => { const st = await refresh();
    if (!st.queue.running) { clearInterval(S.poll); $("#progwrap").classList.remove("on");
      if (reopen) openPage(reopen); else if (S.page) openPage(S.page, S.sel);
      if ($("#tab-susp").classList.contains("on")) loadSuspicious(); } }, 1400);
}
$("#btn-export").onclick = () => {
  if (!S.state.project) return toast(t("open_project_first"), "warn");
  modal(`<h3>${t("export_title")}</h3>
    <label>${t("export_format")}</label><select id="ef">
      <option value="txt">${t("fmt_txt")}</option><option value="json">${t("fmt_json")}</option>
      <option value="html">${t("fmt_html")}</option><option value="pdf">${t("fmt_pdf")}</option>
      <option value="book-html">${t("fmt_book")}</option></select>
    <label>${t("export_path")}</label><input type="text" id="eo">
    <label><input type="checkbox" id="xv"> ${t("x_verified_only")}</label>
    <fieldset id="bk" style="display:none"><legend>${t("book_legend")}</legend>
      <label><input type="checkbox" id="xf" checked> ${t("x_footnotes")}</label>
      <label><input type="checkbox" id="xp" checked> ${t("x_pagenums")}</label>
      <label><input type="checkbox" id="xh" checked> ${t("x_headers")}</label>
      <label>${t("toc_pages")}</label><input type="text" id="xt">
      <button id="eprev" class="small">${t("preview_removals")}</button></fieldset>
    <div class="actions"><button class="primary" id="ego">${t("export_go")}</button><button onclick="closeModal()">${t("close")}</button></div>
    <pre id="eout" style="display:none"></pre>`);
  const sel = $("#ef"); sel.onchange = () => $("#bk").style.display = sel.value === "book-html" ? "block" : "none";
  const opts = () => ({ exclude_footnotes: $("#xf").checked, exclude_page_numbers: $("#xp").checked,
    exclude_running_headers: $("#xh").checked, toc_pages: ($("#xt").value || "").split(",").filter(Boolean).map(Number), chapters: [] });
  $("#eprev").onclick = async () => { const r = await api("export", { format: "book-html", options: opts(), preview: true });
    const o = $("#eout"); o.style.display = "block";
    o.textContent = r.preview.map(x => `[${x.reason}] p${x.page_id} ${x.line_id}: ${x.text}`).join("\n") || t("nothing_removed"); };
  $("#ego").onclick = async () => { try { const r = await api("export", { format: sel.value, out: $("#eo").value || null, options: opts(), verified_only: $("#xv").checked });
    const o = $("#eout"); o.style.display = "block";
    o.textContent = `${t("saved_colon")}\n${r.out}\n${t("complete_pages")}: ${r.report.done}/${r.report.total}` +
      (r.report.incomplete.length ? `\n${t("incomplete")} ${r.report.incomplete.map(x => x.label).join(t("list_sep"))}` : "");
    toast(t("export_done"), "ok"); } catch (e) { toast(e.message, "err"); } };
};

// ---------------------------------------------------------------- theme / help / quit / welcome
function applyTheme(mode) { document.documentElement.dataset.theme = mode === "dark" ? "dark" : "";
  $("#btn-theme").textContent = mode === "dark" ? "☀" : "🌙"; store.set("theme", mode); }
$("#btn-theme").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
$("#btn-help").onclick = () => { showHelp(); };
function showHelp() { modal(`<h3>${t("help_title")}</h3>
  <div class="short">
    <kbd>Enter</kbd><span>${t("sc_enter")}</span>
    <kbd>Ctrl + Z</kbd><span>${t("sc_undo")}</span>
    <kbd>Tab</kbd><span>${t("sc_tab")}</span>
    <kbd>Alt + ↑/↓</kbd><span>${t("sc_alt")}</span>
    <kbd>PageUp / PageDn</kbd><span>${t("sc_pg")}</span>
    <kbd>Ctrl + F</kbd><span>${t("sc_find")}</span>
    <kbd>Ctrl + Enter</kbd><span>${t("sc_verify")}</span>
    <kbd>Ctrl + ${UI_LANG === "en" ? "Wheel" : "وہیل"}</kbd><span>${t("sc_zoom")}</span>
  </div>
  <p class="small muted" style="margin-top:1em">${t("help_text")}</p>
  <div class="actions"><button class="primary" id="btn-improve">${t("how_improve")}</button><button onclick="closeModal()">${t("ok")}</button></div>`);
  $("#btn-improve").onclick = improveModal;
}
function improveModal() {
  modal(`<h3>${t("improve_title")}</h3>
    <p class="small muted">${t("improve_intro")}</p>
    <ol class="rtl" style="font-size:1.05em;line-height:1.9">
      <li>${t("imp1")}</li>
      <li>${t("imp2")}</li>
      <li>${t("imp3")}</li>
      <li>${t("imp4")}</li>
      <li>${t("imp5")}</li>
    </ol>
    <p class="small muted">${t("improve_footer")}</p>
    <div class="actions"><button onclick="closeModal()">${t("close")}</button></div>`);
}
window.improveModal = improveModal;
$("#btn-quit").onclick = async () => { if (S.state?.queue?.running) await api("ocr/pause", {}).catch(() => 0);
  await api("quit", {}).catch(() => 0);
  document.body.innerHTML = `<div class='empty' style='margin:20vh auto'><div class='big'>${t("quit_done")}</div><p class='muted'>${t("quit_text")}</p></div>`; };
function showWelcome() {
  $("#pagetitle").textContent = "";
  $("#lines").innerHTML = `<div class="empty"><div class="big">${t("welcome_title")}</div>
    <p>${t("welcome_text")}</p>
    <div style="margin-top:1em"><button class="primary" onclick="document.getElementById('btn-open').click()">${t("welcome_open")}</button>
    <button onclick="document.getElementById('btn-help').click()">${t("help_btn")}</button></div></div>`;
  $("#overlay").innerHTML = ""; $("#scanimg").removeAttribute("src");
}
function showModelMissing() {
  if ($("#modal").dataset.kind === "model") return;
  modal(`<h3>${t("model_missing_title")}</h3>
    <p>${t("model_missing_text")}</p>
    <p class="small muted" style="direction:ltr">${esc(S.state.model.error || "")}</p>
    <label>${t("model_folder")}</label><input type="text" id="mp" value="models/default">
    <div class="actions"><button class="primary" id="mgo">${t("import_model")}</button></div>
    <fieldset><legend>${t("or_train")}</legend>
      <label>${t("train_folder")}</label><input type="text" id="tr" value="runs/my_model">
      <label>${t("dataset_folder")}</label><input type="text" id="td" value="datasets/hajj_guide">
      <label>steps</label><input type="text" id="ts" value="4000">
      <div class="actions"><button id="tgo">${t("train_start")}</button><button id="tstop">${t("train_stop")}</button></div>
      <pre id="tlog" style="display:none"></pre></fieldset>`, "model");
  $("#mgo").onclick = async () => { try { const r = await api("model/import", { path: $("#mp").value });
    if (r.status === "ok") { closeModal(); await refresh(); toast(t("model_loaded"), "ok"); } else toast(r.error, "err"); }
    catch (e) { toast(e.message, "err"); } };
  $("#tgo").onclick = async () => { await api("train/start", { run: $("#tr").value, datasets: [$("#td").value], steps: +$("#ts").value });
    $("#tlog").style.display = "block";
    const tm = setInterval(async () => { const s = await api("state"); $("#tlog").textContent = s.training.log.join("\n");
      $("#tlog").scrollTop = 1e9; if (!s.training.running) { clearInterval(tm); await refresh(); } }, 2000); };
  $("#tstop").onclick = () => api("train/stop", {});
}

// ---------------------------------------------------------------- misc
function modal(html, kind = "") { $("#modalbox").innerHTML = html; $("#modal").classList.remove("hidden"); $("#modal").dataset.kind = kind; }
function closeModal() { if ($("#modal").dataset.kind === "model" && S.state?.model?.status !== "ok") return;
  $("#modal").classList.add("hidden"); $("#modal").dataset.kind = ""; }
window.closeModal = closeModal; window.openPage = openPage; window.S_page = S_page;
let saveHintT;
function flashSaving() { $("#savehint").textContent = t("saving"); }
function flashSaved() { $("#savehint").textContent = t("saved"); clearTimeout(saveHintT); saveHintT = setTimeout(() => $("#savehint").textContent = "", 1500); }
document.addEventListener("keydown", e => {
  if (e.key === "Escape") return closeModal();
  if (e.target.tagName === "INPUT" && e.key !== "Tab") return;
  if (e.ctrlKey && e.key === "f") { e.preventDefault(); $$(".tabs button")[2].click(); }
  else if (e.key === "Tab" && !e.ctrlKey && !e.altKey) { e.preventDefault(); nextSuspicious(); }
  else if (e.key === "PageDown" || e.key === "PageUp") { const pages = S.state?.project?.pages || [];
    const i = pages.findIndex(p => p.id === S.page), n = pages[i + (e.key === "PageDown" ? 1 : -1)];
    if (n) { e.preventDefault(); openPage(n.id); } }
});

// ---------------------------------------------------------------- language switch
window.onLangChange = async () => {
  if (!S.state) return;
  closeModal();
  await refresh();
  if (S.page) openPage(S.page, S.sel);
  if ($("#tab-susp").classList.contains("on")) loadSuspicious();
};

// ---------------------------------------------------------------- boot
applyTheme(store.get("theme", "light"));
const fs0 = store.get("fs", 21); $("#fontsize").value = fs0; document.documentElement.style.setProperty("--fs-line", fs0 + "px");
refresh().then(st => { const p = st.project?.pages?.[0]; if (p) openPage(p.id); if (st.queue.running) startPolling(); })
  .catch(e => toast(t("connect_err") + e.message, "err", 6000));
