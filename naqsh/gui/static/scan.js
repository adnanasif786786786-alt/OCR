// Naqsh Khwan — simple "picture -> text" scanner. Offline, no libraries.
"use strict";
const $ = s => document.querySelector(s);
function toast(m, k = "") { const el = document.createElement("div"); el.className = "toast " + k; el.textContent = m;
  $("#toasts").appendChild(el); setTimeout(() => { el.style.opacity = 0; setTimeout(() => el.remove(), 250); }, 3000); }
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem("naqsh_" + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("naqsh_" + k, JSON.stringify(v)); } catch {} } };

let currentData = null;   // data URL of chosen image/pdf
let lastResult = null;    // {pc, n} of the last extraction, kept so the badge can be re-translated
let INFO = null;          // /api/info response
let scanId = null;        // id of the last scan on the server, so word lookup needs no re-read
let pageSizes = [];       // [[w,h], ...] of the pages as they were read, for the box overlay
let lastFind = null;      // last /api/find-word answer, kept for re-translation

function applyTheme(mode) { document.documentElement.dataset.theme = mode === "dark" ? "dark" : "";
  $("#theme").textContent = mode === "dark" ? "☀" : "🌙"; store.set("theme", mode); }
$("#theme").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
applyTheme(store.get("theme", "light"));

const fileInput = $("#file");
$("#choose").onclick = () => { fileInput.removeAttribute("capture"); fileInput.click(); };
$("#camera").onclick = () => { fileInput.setAttribute("capture", "environment"); fileInput.click(); };
$("#drop").onclick = e => { if (e.target.tagName !== "INPUT") { fileInput.removeAttribute("capture"); fileInput.click(); } };
["dragover", "dragenter"].forEach(ev => $("#drop").addEventListener(ev, e => { e.preventDefault(); $("#drop").classList.add("drag"); }));
["dragleave", "drop"].forEach(ev => $("#drop").addEventListener(ev, e => { e.preventDefault(); $("#drop").classList.remove("drag"); }));
$("#drop").addEventListener("drop", e => { if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); });
fileInput.onchange = () => { if (fileInput.files[0]) loadFile(fileInput.files[0]); };

function loadFile(f) {
  const isPdf = /pdf$/i.test(f.type) || /\.pdf$/i.test(f.name);
  const r = new FileReader();
  r.onload = () => {
    currentData = r.result;
    $("#result").style.display = "none";
    if (isPdf) {
      $("#pimg").style.display = "none";
      $("#preview").querySelector(".btns").insertAdjacentHTML("afterbegin", "");
      $("#pimg").removeAttribute("src");
    } else {
      $("#pimg").style.display = ""; $("#pimg").src = r.result;
    }
    $("#preview").style.display = "block";
    $("#preview").scrollIntoView({ behavior: "smooth", block: "center" });
  };
  r.readAsDataURL(f);
}
$("#clear").onclick = () => { currentData = null; scanId = null; clearFind();
  $("#preview").style.display = "none"; $("#result").style.display = "none"; fileInput.value = ""; };

function paintConf() {
  if (!lastResult) return;
  const c = $("#conf");
  if (lastResult.allExact) {                       // every page came from the PDF's own text: exact
    c.textContent = t("scan_exact_all", lastResult.n);
    c.className = "badge";
    return;
  }
  const part = lastResult.exact > 0 ? t("scan_exact_part", lastResult.exact, lastResult.pages) : "";
  if (lastResult.pc === null) {
    c.textContent = part + t("scan_conf_na", lastResult.n);
    c.className = "badge";
    return;
  }
  c.textContent = part + t("scan_conf", lastResult.pc, lastResult.n);
  c.className = "badge" + (lastResult.pc < 80 ? " bad" : "");
}

// A document is read a slice of pages at a time: the text appears as it is read,
// the progress line says which page we are on, and a long book is never cut short.
function pageNotes(j) {
  const notes = [];
  const empty = j.empty_pages || [];
  if (empty.length) {
    const nums = empty.slice(0, 8).map(n => n + 1).join(", ") + (empty.length > 8 ? " …" : "");
    notes.push(t("scan_empty_pages", empty.length, nums));
  }
  const unread = (j.pages_total || 0) - (j.pages_done || 0);
  if (unread > 0) notes.push(t("scan_pages_unread", unread));
  return notes;
}

$("#go").onclick = async () => {
  if (!currentData) return;
  $("#spin").style.display = "block"; $("#result").style.display = "none"; $("#go").disabled = true;
  $("#prog").textContent = ""; $("#pagewarn").style.display = "none";
  $("#out").readOnly = true;          // the reading fills it; an edit now would be overwritten
  let j = null, last = null, shown = false;   // "last" is the last answer that worked
  try {
    let body = { image: currentData, engine: $("#engine").value };
    for (;;) {
      const r = await fetch("/api/scan", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
      j = await r.json();
      if (j.status !== "ok") throw new Error(j.error || t("scan_failed"));
      last = j;
      $("#out").value = j.text || "";                   // show the text as it arrives
      if ((j.pages_total || 1) > 1)
        $("#prog").textContent = t("scan_progress", j.pages_done, j.pages_total);
      if (!shown) { $("#result").style.display = "block"; shown = true; }
      if (j.done || !j.upload_id) break;
      body = { upload_id: j.upload_id };
    }
    scanId = j.scan_id || null;
    pageSizes = j.page_sizes || [];
    clearFind();
    $("#findbox").style.display = scanId ? "block" : "none";
    const pages = j.pages || 0, exact = j.exact_pages || 0;
    lastResult = { pc: j.avg_conf == null ? null : Math.round(j.avg_conf * 100), n: j.n_lines,
                   exact, pages, allExact: pages > 0 && exact === pages };
    paintConf();
    const low = (j.lines || []).some(l => l.suspicious);
    $("#lowwarn").style.display = low && !lastResult.allExact ? "block" : "none";
    const notes = pageNotes(j);
    $("#pagewarn").textContent = notes.join(" ");
    $("#pagewarn").style.display = notes.length ? "block" : "none";
    $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
    if (!j.text.trim()) toast(t("scan_no_text"), "warn");
  } catch (e) {
    toast(e.message, "err", 5000);
    if (/model/i.test(e.message)) toast(t("scan_no_model_toast"), "err", 6000);
    if (last && (last.text || "").trim()) {   // keep what was read, and say what is missing
      const notes = pageNotes(last);
      $("#pagewarn").textContent = notes.join(" ");
      $("#pagewarn").style.display = notes.length ? "block" : "none";
    }
  } finally {
    $("#spin").style.display = "none"; $("#go").disabled = false;
    $("#out").readOnly = false; $("#prog").textContent = "";
  }
};

$("#copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("#out").value); toast(t("scan_copied"), "ok"); }
  catch { $("#out").select(); document.execCommand("copy"); toast(t("scan_copied"), "ok"); }
};
$("#dl").onclick = () => {
  const blob = new Blob([$("#out").value], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "naqsh-text.txt"; a.click(); URL.revokeObjectURL(a.href);
};

function paintTitle() {
  if (INFO && INFO.brand) document.title = brandName(INFO.brand) + " — " + t("scan_tab");
}
function paintInfo() {
  paintTitle();
  if (!INFO) return;
  $("#modelline").textContent = INFO.model && INFO.model.status === "ok" ? "" : t("scan_model_missing_line");
  const lan = $("#lanline"); lan.innerHTML = "";
  if (INFO.lan_url) {
    lan.style.marginTop = ".5em";
    lan.innerHTML = t("scan_lan") + "<b style='direction:ltr;display:inline-block'>" + INFO.lan_url + "</b>";
  }
}
// Engines that are not installed on this machine are shown but cannot be chosen.
// Called again on a language change, because the option text comes from data-i18n.
function paintEngines() {
  const sel = $("#engine"), d = INFO || {};
  [["easyocr", "engine_easy_missing"], ["tesseract", "engine_tess_missing"]].forEach(([name, key]) => {
    if (d.engines && d.engines[name] === false) {
      const opt = sel.querySelector('option[value="' + name + '"]');
      if (opt) { opt.disabled = true; opt.textContent = t(key); }
      if (sel.value === name) sel.value = "own";
    }
  });
  // installed, and the Nastaliq fine-tune rather than Tesseract's own urd model
  if (d.engines && d.engines.tesseract !== false && d.tesseract && d.tesseract.nastaliq) {
    const opt = sel.querySelector('option[value="tesseract"]');
    if (opt) opt.textContent = t("engine_tess_nast");
  }
}

window.onLangChange = () => {
  paintInfo(); paintEngines(); paintConf(); paintFindStat();
  if (lastFind) paintHits(lastFind);
};

fetch("/api/info").then(r => r.json()).then(d => {
  INFO = d;
  paintEngines();
  if (d.model && d.model.status !== "ok") toast(t("scan_no_model_info"), "err", 6000);
  paintInfo();
}).catch(() => {});


// ---------------------------------------------------------------- one exact word
// The matching itself happens on the server (naqsh.text.wordmatch): whole words only,
// ی/ي ک/ك ہ/ه folded and harakat ignored unless "exactly as typed" is ticked, and a
// word the scan broke in two is joined back up before it is counted.
function clearFind() {
  lastFind = null;
  $("#findstat").textContent = ""; $("#findstat").className = "findstat";
  $("#findlist").innerHTML = "";
  $("#findcopy").hidden = true;
  document.querySelectorAll("#shot .hit").forEach(el => el.remove());
}

// The lines a match sits in, each once, in page/line order: what the copy button writes.
function hitLines(j) {
  const seen = new Set(), out = [];
  (j && j.matches || []).forEach(m => {
    const key = (m.page || 0) + ":" + (m.line || 0);
    if (seen.has(key)) return;
    seen.add(key);
    out.push({ page: m.page || 0, line: m.line || 0, text: m.line_text || "" });
  });
  out.sort((a, b) => a.page - b.page || a.line - b.line);
  return out.map(x => x.text).filter(t => t.trim());
}

function markTokens(lineText, from, n) {
  const parts = (lineText || "").split(/(\s+)/);      // keep the separators
  let word = -1, out = document.createElement("div");
  out.className = "hitline";
  parts.forEach(piece => {
    if (!piece.trim()) { out.appendChild(document.createTextNode(piece)); return; }
    word += 1;
    const node = (word >= from && word < from + n) ? document.createElement("mark")
                                                   : document.createTextNode(piece);
    if (node.tagName) { node.textContent = piece; }
    out.appendChild(node);
  });
  return out;
}

function paintHits(j) {
  const list = $("#findlist"); list.innerHTML = "";
  (j.matches || []).forEach(m => {
    const row = markTokens(m.line_text, m.word_index, m.n_tokens);
    const meta = document.createElement("span");
    meta.className = "meta";
    const bits = [t("find_where", (m.page || 0) + 1, (m.line || 0) + 1)];
    if (m.conf != null) bits.push(t("find_conf", Math.round(m.conf * 100)));
    if (m.kind === "joined") bits.push(t("find_joined"));
    if (!m.exact) bits.push("~");
    meta.textContent = bits.join(" · ");
    row.appendChild(meta);
    row.onclick = () => flash(m);
    list.appendChild(row);
  });
  $("#findcopy").hidden = hitLines(j).length === 0;
  drawBoxes(j.matches || []);
}

// Boxes over the preview picture — only meaningful for a single-page picture.
function drawBoxes(matches) {
  document.querySelectorAll("#shot .hit").forEach(el => el.remove());
  const img = $("#pimg");
  if (!img || !img.src || img.style.display === "none" || !pageSizes.length) return;
  const sw = img.clientWidth / pageSizes[0][0], sh = img.clientHeight / pageSizes[0][1];
  if (!isFinite(sw) || !isFinite(sh) || !sw || !sh) return;
  matches.filter(m => (m.page || 0) === 0 && m.bbox).forEach(m => {
    const d = document.createElement("div");
    d.className = "hit" + (m.exact ? "" : " part");
    d.style.left = (m.bbox[0] * sw) + "px";
    d.style.top = (m.bbox[1] * sh) + "px";
    d.style.width = Math.max(3, (m.bbox[2] - m.bbox[0]) * sw) + "px";
    d.style.height = Math.max(3, (m.bbox[3] - m.bbox[1]) * sh) + "px";
    $("#shot").appendChild(d);
  });
}

function flash(m) {
  if ((m.page || 0) !== 0) return;
  $("#preview").scrollIntoView({ behavior: "smooth", block: "center" });
}

async function findWord() {
  const word = $("#findq").value.trim();
  if (!word) return;
  if (!scanId) { toast(t("find_expired"), "warn"); return; }
  $("#findstat").textContent = t("find_working"); $("#findstat").className = "findstat";
  try {
    const r = await fetch("/api/find-word", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scan_id: scanId, word, mode: $("#findstrict").checked ? "strict" : "urdu",
                             allow_part: $("#findpart").checked }) });
    const j = await r.json();
    if (j.status !== "ok") {
      clearFind();
      $("#findstat").textContent = j.status === "no_scan" ? t("find_expired") : (j.error || t("scan_failed"));
      $("#findstat").className = "findstat none";
      return;
    }
    lastFind = j;
    paintFindStat();
    paintHits(j);
  } catch (e) { toast(e.message, "err"); }
}

function paintFindStat() {
  if (!lastFind) return;
  const el = $("#findstat");
  const parts = lastFind.total - lastFind.count;
  if (!lastFind.count) {
    el.textContent = t("find_none", lastFind.query) + (parts ? " · " + t("find_part_note", parts) : "");
    el.className = "findstat none";
    return;
  }
  el.textContent = t("find_count", lastFind.count) + (parts ? " · " + t("find_part_note", parts) : "");
  el.className = "findstat";
}

$("#findcopy").onclick = async () => {
  const text = hitLines(lastFind).join("\n");
  if (!text) return;
  try { await navigator.clipboard.writeText(text); toast(t("scan_copied"), "ok"); }
  catch {
    const ta = document.createElement("textarea");     // older browsers, and http:// on a phone
    ta.value = text; ta.style.position = "fixed"; ta.style.opacity = 0;
    document.body.appendChild(ta); ta.select();
    try { document.execCommand("copy"); toast(t("scan_copied"), "ok"); }
    catch { toast(t("scan_failed"), "err"); }
    ta.remove();
  }
};
$("#findgo").onclick = findWord;
$("#findq").addEventListener("keydown", e => { if (e.key === "Enter") findWord(); });
["#findstrict", "#findpart"].forEach(sel => $(sel).addEventListener("change", () => { if (lastFind) findWord(); }));
window.addEventListener("resize", () => { if (lastFind) drawBoxes(lastFind.matches || []); });
