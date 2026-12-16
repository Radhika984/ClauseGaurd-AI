"use strict";
/* ClauseGuard AI dashboard. Talks only to the existing FastAPI endpoints:
   GET /health and POST /api/v1/analyze (multipart field "file"). Renders exactly what the API returns. */

const API_ANALYZE = "/api/v1/analyze";
const API_HEALTH = "/health";
const ACCEPTED = [".pdf", ".docx"];
const PAGE = 40;
const SEVS = ["HIGH", "MEDIUM", "LOW"];
const SEV_ORDER = { HIGH: 0, MEDIUM: 1, LOW: 2 };

const $ = (id) => document.getElementById(id);
let selectedFile = null;
let current = null;      // last AnalysisResult
let shown = PAGE;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function pct(x) { return x == null ? "–" : Math.round(x * 100) + "%"; }
function plural(n, one, many) { return `${n} ${n === 1 ? one : (many || one + "s")}`; }
function icon(name) { return `<svg><use href="#i-${name}"/></svg>`; }
function where(prov) {
  const parts = [];
  if (prov && prov.page_numbers && prov.page_numbers.length) parts.push("p. " + prov.page_numbers.join(", "));
  if (prov && prov.section) parts.push(prov.section);
  return parts.join(" · ");
}
function highlight(sentence, match) {
  const text = esc(sentence);
  if (!match) return text;
  const m = esc(match);
  const i = text.toLowerCase().indexOf(m.toLowerCase());
  return i < 0 ? text : text.slice(0, i) + "<mark>" + text.slice(i, i + m.length) + "</mark>" + text.slice(i + m.length);
}
function isDetected(c) { return !c.needs_review && c.clause_type !== "NONE" && c.clause_type !== "UNCLASSIFIED"; }

/* ---------- backend status ---------- */
async function checkHealth() {
  try {
    const r = await fetch(API_HEALTH, { cache: "no-store" });
    if (!r.ok) throw new Error();
    const h = await r.json();
    $("status-dot").className = "dot ok";
    $("status-text").textContent = "Backend online";
    $("status-sub").textContent = `Classifier: ${h.clause_model_kind}`;
  } catch {
    $("status-dot").className = "dot bad";
    $("status-text").textContent = "Backend unreachable";
    $("status-sub").textContent = "Start the FastAPI server";
  }
}

/* ---------- file selection ---------- */
function setFile(file) {
  hideError();
  if (!file) return;
  const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
  if (!ACCEPTED.includes(ext)) {
    showError(`"${file.name}" is not supported. Upload a PDF or DOCX file.`);
    return;
  }
  selectedFile = file;
  $("file-name").textContent = file.name;
  $("file-size").textContent = `${ext.slice(1).toUpperCase()} · ${(file.size / 1024).toFixed(file.size < 102400 ? 1 : 0)} KB`;
  $("filebar").hidden = false;
  $("analyze-btn").disabled = false;
}

function showError(msg) { $("error").textContent = msg; $("error").hidden = false; }
function hideError() { $("error").hidden = true; }

/* ---------- analysis ---------- */
async function analyze() {
  if (!selectedFile) return;
  hideError();
  $("analyze-btn").disabled = true;
  $("reset-btn").disabled = true;
  $("progress").hidden = false;
  const t0 = performance.now();
  const tick = setInterval(() => {
    const s = Math.round((performance.now() - t0) / 1000);
    $("progress-text").textContent = `Analyzing ${selectedFile.name} · ${s}s elapsed` +
      (s >= 20 ? " · the first request after the server starts or wakes can take up to a minute while the model loads." : "");
  }, 500);

  try {
    const body = new FormData();
    body.append("file", selectedFile);
    const r = await fetch(API_ANALYZE, { method: "POST", body });
    let data = null;
    try { data = await r.json(); } catch { /* non-JSON error page */ }
    if (!r.ok) {
      let detail = data && data.detail;
      if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
      throw new Error(detail || `Request failed (HTTP ${r.status}).`);
    }
    current = data;
    render(data);
  } catch (e) {
    showError(e instanceof TypeError ? "Could not reach the backend. Check that the FastAPI server is running." : e.message);
  } finally {
    clearInterval(tick);
    $("progress").hidden = true;
    $("progress-text").textContent = "Analyzing…";
    $("analyze-btn").disabled = !selectedFile;
    $("reset-btn").disabled = false;
  }
}

/* ---------- rendering ---------- */
function render(d) {
  const clauses = d.clauses || [];
  const risks = (d.risks || []).slice().sort((a, b) => (SEV_ORDER[a.severity_hint] ?? 9) - (SEV_ORDER[b.severity_hint] ?? 9));
  const doc = d.document || {};
  const detected = clauses.filter(isDetected);
  const review = clauses.filter((c) => c.needs_review);
  const none = clauses.filter((c) => !c.needs_review && c.clause_type === "NONE");
  const types = groupTypes(detected);
  const sev = { HIGH: 0, MEDIUM: 0, LOW: 0 };
  risks.forEach((r) => { if (r.severity_hint in sev) sev[r.severity_hint]++; });
  const ms = (d.trace || []).reduce((s, t) => s + (t.duration_ms || 0), 0);
  const classifier = clauses.length ? String(clauses[0].classifier || "").split(":")[0] : "–";

  $("sum-file").textContent = doc.filename || "Contract";
  const meta = [String(doc.file_type || "").toUpperCase()];
  if (doc.page_count) meta.push(plural(doc.page_count, "page"));
  meta.push(plural((doc.paragraphs || []).length, "paragraph"));
  meta.push(d.contract_id);
  $("sum-meta").textContent = meta.join(" · ");
  $("model-chip").textContent = "Classifier · " + classifier;

  const stats = [
    ["Clause units", clauses.length],
    ["Clause types", types.length, "of 41"],
    ["Typed units", detected.length],
    ["Below threshold", review.length],
    ["Screening flags", risks.length, "", sev.HIGH ? "high" : ""],
    ["Processing", (ms / 1000).toFixed(1), "s"],
  ];
  $("stats").innerHTML = stats.map(([k, v, s, cls]) =>
    `<div><dt>${esc(k)}</dt><dd class="${cls || ""}">${esc(v)}${s ? `<small>${esc(s)}</small>` : ""}</dd></div>`).join("");

  const n = clauses.length || 1;
  const comp = [["c-detected", "Typed clause units", detected.length], ["c-review", "Below confidence threshold", review.length],
    ["c-none", "No CUAD category", none.length]];
  $("comp-bar").innerHTML = comp.map(([c, l, v]) => v ? `<span class="${c}" style="width:${(v / n) * 100}%" title="${esc(l)}: ${v}"></span>` : "").join("");
  $("comp-legend").innerHTML = comp.map(([c, l, v]) => `<span><i class="${c}"></i>${esc(l)} · <b>${v}</b></span>`).join("");

  $("sum-sentence").textContent =
    `The contract was split into ${plural(clauses.length, "clause unit")}. The classifier assigned ` +
    `${plural(types.length, "distinct clause type")} to ${plural(detected.length, "unit")}; ` +
    `${review.length} ${review.length === 1 ? "unit was" : "units were"} below the confidence threshold and ` +
    `${none.length} matched no CUAD category. Rule screening raised ${plural(risks.length, "flag")}` +
    (risks.length ? ` (${sev.HIGH} high, ${sev.MEDIUM} medium, ${sev.LOW} low severity hint).` : ".");

  renderFlags(risks, sev, clauses);
  renderTypes(types, review.length, none.length);
  buildFilter(types, review.length, none.length, clauses.length);
  shown = PAGE;
  renderClauses();
  renderPipeline(d);

  $("nav-flags").textContent = risks.length || "";
  document.querySelectorAll(".nav a.needs-result").forEach((a) => a.classList.remove("disabled"));
  $("results").hidden = false;
  $("summary").scrollIntoView({ behavior: "smooth", block: "start" });
}

function groupTypes(detected) {
  const map = new Map();
  detected.forEach((c) => {
    const g = map.get(c.clause_type) || { type: c.clause_type, n: 0, top: 0 };
    g.n++; g.top = Math.max(g.top, c.type_confidence || 0);
    map.set(c.clause_type, g);
  });
  return [...map.values()].sort((a, b) => b.n - a.n || a.type.localeCompare(b.type));
}

function renderFlags(risks, sev, clauses) {
  $("sev-tally").innerHTML = SEVS.map((s) =>
    `<div class="sev ${s}"><b>${sev[s]}</b><span>${s.charAt(0) + s.slice(1).toLowerCase()}<br>severity hint</span></div>`).join("");
  if (!risks.length) {
    $("flags").innerHTML = `<p class="empty">No screening rule matched this contract's wording.</p>`;
    return;
  }
  const byId = new Map(clauses.map((c) => [c.clause_id, c]));
  $("flags").innerHTML = risks.map((r) => {
    const c = byId.get(r.clause_id);
    const label = c && isDetected(c) ? `<span class="type-tag">${esc(c.clause_type)}</span>` : "";
    return `<article class="flag ${esc(r.severity_hint)}">
      <div class="flag-head">
        <span class="sev-tag ${esc(r.severity_hint)}">${esc(r.severity_hint || "FLAG")}</span>
        <span class="flag-cat">${esc(r.category)}</span>${label}
        <span class="flag-loc">${esc(where(r.provenance))}</span>
      </div>
      <blockquote class="evidence">${highlight(r.evidence_text, r.matched_text)}</blockquote>
      <p class="flag-why">${esc(r.explanation)}</p>
      <p class="flag-rule">${esc(r.rule_id)} · ruleset ${esc(r.ruleset_version)}</p>
    </article>`;
  }).join("");
}

function renderTypes(types, nReview, nNone) {
  $("types-count").textContent = `${types.length} of 41`;
  const max = Math.max(1, ...types.map((t) => t.n), nReview, nNone);
  const row = (filter, name, n, cls, title) =>
    `<li class="${cls}" data-filter="${esc(filter)}" title="${esc(title)}"><span class="t-name">${esc(name)}</span>
      <span class="t-bar"><span style="width:${(n / max) * 100}%"></span></span><span class="t-n">${n}</span></li>`;
  const rows = types.map((t) => row("type:" + t.type, t.type, t.n, "", `Top confidence ${pct(t.top)}`));
  if (!types.length) rows.push(`<li class="sub" style="cursor:default"><span class="t-name">No clause type above the confidence threshold.</span></li>`);
  let first = true;
  const sep = () => { const s = first ? " sep" : ""; first = false; return s; };
  if (nReview) rows.push(row("review", "Below confidence threshold", nReview, "sub rv" + sep(), "Model confidence under the threshold"));
  if (nNone) rows.push(row("none", "No CUAD category (NONE)", nNone, "sub" + sep(), "Classified as NONE"));
  $("types").innerHTML = rows.join("");
  markActiveType();
}

function buildFilter(types, nReview, nNone, nAll) {
  const opts = [["detected", "All detected clause types"]];
  types.forEach((t) => opts.push(["type:" + t.type, `${t.type} (${t.n})`]));
  if (nReview) opts.push(["review", `Below confidence threshold (${nReview})`]);
  if (nNone) opts.push(["none", `No CUAD category (${nNone})`]);
  opts.push(["all", `All clause units (${nAll})`]);
  $("filter").innerHTML = opts.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("");
  $("search").value = "";
}

function filtered() {
  const f = $("filter").value;
  const q = $("search").value.trim().toLowerCase();
  return (current.clauses || []).filter((c) => {
    if (f === "detected" && !isDetected(c)) return false;
    if (f === "review" && !c.needs_review) return false;
    if (f === "none" && (c.needs_review || c.clause_type !== "NONE")) return false;
    if (f.startsWith("type:") && !(isDetected(c) && c.clause_type === f.slice(5))) return false;
    return !q || c.text.toLowerCase().includes(q);
  });
}

function renderClauses() {
  const list = filtered();
  const page = list.slice(0, shown);
  $("clauses-shown").textContent = list.length
    ? `Showing ${page.length} of ${plural(list.length, "unit")}`
    : "No clause units match this filter";
  if (!page.length) {
    $("clauses").innerHTML = `<tr class="no-rows"><td colspan="4">No clause units match this filter.</td></tr>`;
  } else {
    $("clauses").innerHTML = page.map((c) => {
      let tag;
      if (c.needs_review) tag = `<span class="type-tag review">Below threshold</span>` +
        (c.raw_label ? `<span class="guess">Top guess: ${esc(c.raw_label)}</span>` : "");
      else if (c.clause_type === "NONE") tag = `<span class="type-tag none">NONE</span>`;
      else tag = `<span class="type-tag">${esc(c.clause_type)}</span>`;
      const long = c.text.length > 300;
      const conf = c.type_confidence;
      const prov = c.provenance || {};
      const pg = prov.page_numbers && prov.page_numbers.length ? "Page " + prov.page_numbers.join(", ") : "";
      return `<tr>
        <td>${tag}</td>
        <td><div class="c-text${long ? " clamp" : ""}">${esc(c.text)}</div>
          ${long ? `<button type="button" class="linkish" data-toggle>Show full text</button>` : ""}</td>
        <td><div class="conf"><span class="meter${c.needs_review ? " low" : ""}"><span style="width:${conf == null ? 0 : conf * 100}%"></span></span>${pct(conf)}</div></td>
        <td class="loc">${pg ? `<b>${esc(pg)}</b>` : ""}${esc(prov.section || "")}</td>
      </tr>`;
    }).join("");
  }
  $("more-btn").hidden = list.length <= shown;
  markActiveType();
}

function markActiveType() {
  const f = $("filter").value;
  document.querySelectorAll("#types li[data-filter]").forEach((li) => li.classList.toggle("active", li.dataset.filter === f));
}

function renderPipeline(d) {
  $("trace").innerHTML = (d.trace || []).map((t) => `<li>
      <div class="tl-head"><span class="tl-ok${t.status === "ok" ? "" : " err"}">${icon(t.status === "ok" ? "check" : "x")}</span>${esc(t.agent)}</div>
      <div class="tl-meta">${t.status === "ok" ? "Completed" : "Error"} · ${(t.duration_ms / 1000).toFixed(2)} s${t.n_outputs != null ? " · " + plural(t.n_outputs, "output") : ""}</div>
    </li>`).join("");
  $("warnings").innerHTML = (d.warnings || []).map((w) => `<li>${esc(w)}</li>`).join("");
  $("pending").innerHTML = (d.pending_agents || []).map((p) => `<li title="${esc(p)}">${esc(p.split(" (")[0])}</li>`).join("");
}

function reset() {
  selectedFile = null; current = null;
  $("file-input").value = "";
  $("filebar").hidden = true;
  $("analyze-btn").disabled = true;
  $("results").hidden = true;
  $("nav-flags").textContent = "";
  document.querySelectorAll(".nav a.needs-result").forEach((a) => a.classList.add("disabled"));
  hideError();
}

/* ---------- navigation highlight ---------- */
function setupNav() {
  const links = [...document.querySelectorAll(".nav a")];
  links.forEach((a) => a.classList.toggle("disabled", a.classList.contains("needs-result")));
  const obs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
    });
  }, { rootMargin: "-20% 0px -70% 0px" });
  links.forEach((a) => { const t = document.querySelector(a.getAttribute("href")); if (t) obs.observe(t); });
}

/* ---------- events ---------- */
$("file-input").addEventListener("change", (e) => setFile(e.target.files[0]));
const dz = $("dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("analyze-btn").addEventListener("click", analyze);
$("reset-btn").addEventListener("click", reset);
$("filter").addEventListener("change", () => { shown = PAGE; renderClauses(); });
$("search").addEventListener("input", () => { shown = PAGE; renderClauses(); });
$("more-btn").addEventListener("click", () => { shown += PAGE; renderClauses(); });
$("types").addEventListener("click", (e) => {
  const li = e.target.closest("li[data-filter]");
  if (!li) return;
  $("filter").value = li.dataset.filter;
  $("search").value = "";
  shown = PAGE; renderClauses();
  $("clauses-panel").scrollIntoView({ behavior: "smooth", block: "start" });
});
$("clauses").addEventListener("click", (e) => {
  const b = e.target.closest("[data-toggle]");
  if (!b) return;
  const t = b.previousElementSibling;
  const collapsed = t.classList.toggle("clamp");
  b.textContent = collapsed ? "Show full text" : "Show less";
});

setupNav();
checkHealth();
