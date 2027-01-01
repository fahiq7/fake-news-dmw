/* Vanilla JS front-end. All dynamic values are inserted via esc() to avoid XSS. */
const API = "";                       // same origin (FastAPI serves this folder)
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v * 100).toFixed(1) + "%";
const charts = {}, chartConfigs = {};

/* ---------------- theme ---------------- */
const isDark = () => document.documentElement.dataset.theme === "dark";
function paintTheme() {
  const css = getComputedStyle(document.documentElement);
  Chart.defaults.color = css.getPropertyValue("--muted").trim();
  Chart.defaults.borderColor = css.getPropertyValue("--grid").trim();
  Chart.defaults.elements.arc.borderColor = css.getPropertyValue("--card").trim();
  $("theme").textContent = isDark() ? "Use light theme" : "Use dark theme";
}
$("theme").onclick = () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("truthlens-theme", next); } catch (_) {}
  paintTheme();
  Object.entries(chartConfigs).forEach(([id, config]) => drawChart(id, config));
};
paintTheme();

async function api(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

function drawChart(id, config) {
  if (!$(id)) return;
  chartConfigs[id] = config;
  if (charts[id]) charts[id].destroy();
  const empty = !config.data.datasets.some((d) => d.data.some((v) => v > 0));
  $(id).parentElement.classList.toggle("empty", empty);
  if (empty) { delete charts[id]; return; }
  charts[id] = new Chart($(id), { ...config, options: { responsive: true, maintainAspectRatio: false, ...(config.options || {}) } });
}

function table(rows, cols) {
  if (!rows.length) return '<p class="muted">No data yet. Analyze some articles or run the seed script.</p>';
  const head = cols.map((c) => `<th>${esc(c.label)}</th>`).join("");
  const body = rows.map((r) => "<tr>" + cols.map((c) => `<td class="${c.wrap ? "wrap" : ""}">${esc(c.fmt ? c.fmt(r[c.key], r) : r[c.key])}</td>`).join("") + "</tr>").join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

/* ---------------- tabs ---------------- */
document.querySelectorAll(".tab[data-tab]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab[data-tab]").forEach((t) => t.classList.toggle("active", t === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === b.dataset.tab));
  if (b.dataset.tab === "evaluation") loadEvaluation();
  if (b.dataset.tab === "overview") loadOverview();
  if (b.dataset.tab === "history") loadHistory();
  $("page-title").textContent = b.textContent;
  showHelp(b.dataset.tab);
}));

/* ---------------- 1. detector ---------------- */
const SAMPLES = {
  fake: "SHOCKING: secret leaked memo EXPOSES the truth they are hiding from you!!! Share before they delete this!",
  real: "The health department published results of a clinical trial and recommended seasonal vaccination, officials said on Monday.",
};
const MAX_CHARS = 20000, SHORT_WORDS = 50;
const wordCount = (t) => (t.trim().match(/\S+/g) || []).length;
function updateCounts() {
  const t = $("text").value, w = wordCount(t);
  $("counts").textContent = `${w} words, ${t.length} characters` + (t.length > MAX_CHARS ? ` (limit ${MAX_CHARS})` : w && w < SHORT_WORDS ? ". Short text: results may be unreliable, especially with SVM." : "");
}
function setText(t) { $("text").value = t; $("result").hidden = true; $("error").hidden = true; updateCounts(); $("text").focus(); }
$("text").oninput = () => { $("result").hidden = true; $("error").hidden = true; updateCounts(); };
$("sample-fake").onclick = () => setText(SAMPLES.fake);
$("sample-real").onclick = () => setText(SAMPLES.real);
$("clear").onclick = $("again").onclick = () => { setText(""); $("topic").value = $("source").value = ""; };

function termChips(terms, cls) {
  return terms.length ? `<div class="chips">${terms.map((t) => `<span class="chip ${cls}" title="contribution ${t.weight}">${esc(t.term)}</span>`).join("")}</div>` : '<p class="muted">none</p>';
}

// Never show a rounded 100% or 0%: a model score is not certainty.
const shown = (p) => p >= 0.9995 ? ">99.9%" : p < 0.0005 ? "<0.1%" : pct(p);
// Display bands chosen for this interface, not a statistical standard.
const band = (c) => c >= 0.9 ? "High model confidence" : c >= 0.7 ? "Moderate model confidence" : "Low model confidence: close to a coin toss";
const meter = (name, p, cls) => `<div class="meter ${cls}"><div><span>${name}</span><b>${shown(p)}</b></div><div class="track"><i style="width:${(p * 100).toFixed(2)}%"></i></div></div>`;

function renderPrediction(r) {
  const features = r.vectorizer === "bow" ? "Bag of Words" : "TF-IDF";
  return `<div class="card verdict ${esc(r.label)}">
    <h3>${esc(r.model_label)}</h3>
    <p class="big">${r.label === "FAKE" ? "Fake" : "Real"} news</p>
    <p class="conf"><b>${shown(r.confidence)}</b> <span>model confidence in "${r.label === "FAKE" ? "Fake" : "Real"}"</span></p>
    <p class="band">${band(r.confidence)}</p>
    ${meter("Real news", r.real_probability, "real")}${meter("Fake news", r.fake_probability, "fake")}
    <p class="muted">Features: ${features}. Time: ${esc(r.processing_time_ms)} ms.${r.warehouse_id ? " Saved as record " + esc(r.warehouse_id) + "." : ""}</p>
    <h4 class="fake">Terms weighted towards fake</h4>${termChips(r.top_fake_terms, "fake")}
    <h4 class="real">Terms weighted towards real</h4>${termChips(r.top_real_terms, "real")}
    <p class="muted">These weights describe the model, not whether any claim is true.</p></div>`;
}

function renderStep(s) {
  const out = Array.isArray(s.output) ? s.output.map((t) => `<span class="token">${esc(t)}</span>`).join("") : `<code>${esc(s.output)}</code>`;
  return `<div class="step"><b>${esc(s.step)} <span class="muted">— ${esc(s.description)}</span></b>${out}</div>`;
}

async function analyze(all) {
  const btn = $(all ? "compare" : "analyze"), err = $("error");
  if (btn.disabled) return;
  const label = btn.textContent, locked = ["text", "clear", "sample-fake", "sample-real", "model", "vectorizer", "analyze", "compare", "save-cmp"];
  err.hidden = true;
  const text = $("text").value.trim();
  $("result").hidden = true;
  const problem = !text ? "Enter some news text first." : text.length < 10 ? "Enter at least 10 characters." : text.length > MAX_CHARS ? `Shorten the text to ${MAX_CHARS} characters or fewer.` : "";
  if (problem) { err.textContent = problem; err.hidden = false; return; }
  btn.textContent = "Analyzing…";
  locked.forEach((id) => ($(id).disabled = true));
  try {
    const data = await api("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model: all ? "both" : $("model").value, vectorizer: all ? "all" : $("vectorizer").value, log: all ? $("save-cmp").checked : true,
        topic: $("topic").value.trim() || null, source: $("source").value.trim() || null }),
    });
    if (!Array.isArray(data?.results) || !data.results.length || data.results.some((r) => !["REAL", "FAKE"].includes(r.label) || !Number.isFinite(r.confidence)))
      throw new Error("The server sent an unexpected response.");
    if (all && data.results.length !== 4) throw new Error("The backend did not return four results. Restart it and try again.");
    $("warn").hidden = !data.warning; $("warn").textContent = data.warning || "";
    $("predictions").innerHTML = data.results.map(renderPrediction).join("") +
      (!all && data.models_agree !== null ? `<div class="card"><h3>Model agreement</h3><span class="badge ${data.models_agree ? "REAL" : "FAKE"}">${data.models_agree ? "Models agree" : "Models disagree"}</span></div>` : "");
    $("lexical").innerHTML = Object.entries(data.lexical_features).map(([k, v]) => `<div><b>${esc(v)}</b><span>${esc(k.replace(/_/g, " "))}</span></div>`).join("");
    $("steps").innerHTML = data.preprocessing_steps.map(renderStep).join("");
    renderComparison(all ? data.results : null);
    $("result").hidden = false;
  } catch (e) { err.textContent = e instanceof TypeError ? "Could not reach the backend. Check that it is running, then try again." : "Analysis failed: " + e.message; err.hidden = false; }
  finally { btn.textContent = label; locked.forEach((id) => ($(id).disabled = false)); }
}
$("analyze").onclick = () => analyze(false);
$("compare").onclick = () => analyze(true);

function renderComparison(results) {
  $("comparison").hidden = !results;
  if (!results) return;
  const fake = results.filter((r) => r.label === "FAKE").length, top = Math.max(fake, 4 - fake);
  $("cmp-summary").textContent = top === 4 ? `All four setups say ${fake ? "Fake" : "Real"}.` : top === 3 ? `Three of four setups say ${fake === 3 ? "Fake" : "Real"}.` : "The setups are split two against two.";
  drawChart("cmp-chart", { type: "bar", data: { labels: results.map((r) => short({ model_name: r.model, vectorizer: r.vectorizer })),
      datasets: [["Real %", "real_probability", "#12805c"], ["Fake %", "fake_probability", "#c2362b"]].map(([l, k, backgroundColor]) => ({ label: l, backgroundColor, data: results.map((r) => +(r[k] * 100).toFixed(2)) })) },
    options: { indexAxis: "y", scales: { x: { stacked: true, max: 100 }, y: { stacked: true } } } });
}

/* ---------------- 2. evaluation ---------------- */
async function loadEvaluation() {
  const metrics = await api("/api/models/metrics");
  const name = (m) => `${m.model_label} + ${m.vectorizer.toUpperCase()}`;
  $("metrics-table").innerHTML = table(metrics.map((m) => ({ name: name(m), ...m.metrics, n_train: m.n_train, n_test: m.n_test, n_features: m.n_features, dataset: m.dataset })), [
    { key: "name", label: "Model" }, { key: "accuracy", label: "Accuracy" }, { key: "precision", label: "Precision" },
    { key: "recall", label: "Recall" }, { key: "f1", label: "F1" }, { key: "n_features", label: "Features" }, { key: "n_test", label: "Test rows" }]) +
    `<p class="muted">Dataset: ${esc(metrics[0]?.dataset || "-")} · ${esc(metrics[0]?.n_train || 0)} training rows</p>`;
  drawChart("metrics-chart", { type: "bar", data: { labels: metrics.map(name),
    datasets: ["accuracy", "precision", "recall", "f1"].map((k) => ({ label: k, data: metrics.map((m) => m.metrics[k]) })) },
    options: { scales: { y: { min: 0, max: 1 } } } });
  $("confusions").innerHTML = metrics.map((m) => {
    const [[tn, fp], [fn, tp]] = m.metrics.confusion_matrix;
    return `<div class="card"><h3>${esc(name(m))}</h3><div class="cm">
      <span></span><span class="hd">pred REAL</span><span class="hd">pred FAKE</span>
      <span class="hd">actual REAL</span><div class="cell good">${tn}</div><div class="cell bad">${fp}</div>
      <span class="hd">actual FAKE</span><div class="cell bad">${fn}</div><div class="cell good">${tp}</div></div></div>`;
  }).join("");
  loadTopFeatures();
}

async function loadTopFeatures() {
  const d = await api(`/api/models/top-features?model=${$("tf-model").value}&vectorizer=${$("tf-vec").value}&k=15`);
  const bars = (list, cls) => {
    const max = Math.max(...list.map((t) => Math.abs(t.weight)), 1e-9);
    return list.map((t) => `<div class="termrow"><span>${esc(t.term)}</span><i class="${cls}" style="width:${(Math.abs(t.weight) / max * 140).toFixed(0)}px;background:var(--${cls})"></i><span class="muted">${esc(t.weight)}</span></div>`).join("");
  };
  $("tf-fake").innerHTML = bars(d.fake, "fake"); $("tf-real").innerHTML = bars(d.real, "real");
}
$("tf-model").onchange = loadTopFeatures; $("tf-vec").onchange = loadTopFeatures;

/* ---------------- overview ---------------- */
const REAL = "#12805c", FAKE = "#c2362b", BLUE = "#2b59c3", NAVY = "#7085bd";
const short = (m) => `${m.model_name === "svm" ? "SVM" : "Naive Bayes"} + ${m.vectorizer === "bow" ? "BoW" : "TF-IDF"}`;
const when = (iso) => new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
let loading = false, again = false;
const localDay = (d) => d.toLocaleDateString("en-CA");
function dashQuery(dateOnly) {
  const q = new URLSearchParams({ tz: -new Date().getTimezoneOffset() }), period = $("d-period").value;
  let from = "", to = "";
  if (period === "custom") { from = $("d-from").value; to = $("d-to").value; }
  else if (period !== "all") { const d = new Date(); to = localDay(d); d.setDate(d.getDate() - (Number(period) - 1)); from = localDay(d); }
  if (from && to && from > to) throw new Error("the From date is after the To date");
  if (from) q.set("date_from", from);
  if (to) q.set("date_to", to);
  if (!dateOnly && $("d-model").value) q.set("model", $("d-model").value);
  if (!dateOnly && $("d-label").value) q.set("label", $("d-label").value);
  return "?" + q;
}

async function loadOverview() {
  if (loading) { again = true; return; }
  loading = true; $("refresh").disabled = true; $("status").classList.remove("error"); $("status").textContent = "Loading…";
  try { await renderOverview(); $("ov-body").hidden = false; $("status").textContent = "Updated " + new Date().toLocaleTimeString(); }
  catch (e) { $("status").classList.add("error"); $("status").textContent = `Could not load the overview (${e.message}). Check the filters and that the backend is running, then press Refresh.`; $("ov-body").hidden = true; }
  finally { loading = false; $("refresh").disabled = false; if (again) { again = false; loadOverview(); } }
}

async function renderOverview() {
  const [sum, timeline, topics, sources, models, recent, buckets, agree, catalog] = await Promise.all(
    ["summary", "timeline", "by_topic", "by_source", "model_comparison", "recent", "confidence_buckets", "model_agreement", "catalog"].map((n) => api("/api/analytics/" + n + (n === "catalog" ? "" : dashQuery(n === "model_agreement")))));
  const oneClass = !!$("d-label").value;
  ["topic-chart", "source-table"].forEach((id) => ($(id).closest(".card").hidden = oneClass));
  const n = sum.total_predictions;
  const max = Math.max(0, ...models.map((m) => m.predictions_logged));
  const top = models.filter((m) => max && m.predictions_logged === max).map(short);
  $("demo-note").hidden = !n;
  $("d-empty").hidden = !!n;
  const kpi = (v, l, c = "") => `<div class="kpi ${c}"><b>${esc(v)}</b><span>${esc(l)}</span></div>`;
  $("kpis").innerHTML = kpi(n, "Prediction records") + kpi(sum.real_predictions, "Predicted real", "real") + kpi(sum.fake_predictions, "Predicted fake", "fake") +
    kpi(n ? pct(sum.avg_confidence) : "–", "Average confidence") + kpi(top.join(", ") || "–", top.length > 1 ? "Most used models (tied)" : "Most used model", "text") +
    kpi(recent[0] ? when(recent[0].created_at) : "–", "Latest prediction", "text");
  drawChart("split-chart", { type: "doughnut", data: { labels: ["Real", "Fake"], datasets: [{ data: [sum.real_predictions, sum.fake_predictions], backgroundColor: [REAL, FAKE] }] } });
  drawChart("usage-chart", { type: "bar", data: { labels: models.map(short), datasets: [{ label: "Predictions", data: models.map((m) => m.predictions_logged), backgroundColor: BLUE }] } });
  drawChart("perf-chart", { type: "bar", data: { labels: models.map(short), datasets: [["Accuracy", "accuracy", NAVY], ["F1", "f1_fake", BLUE]].map(([label, k, backgroundColor]) => ({ label, backgroundColor, data: models.map((m) => +(m[k] * 100).toFixed(2)) })) },
    options: { scales: { y: { min: 0, max: 100 } } } });
  $("recent-table").innerHTML = table(recent, [{ key: "text_snippet", label: "Text", wrap: true, fmt: (v) => v.length > 110 ? v.slice(0, 110) + "…" : v }, { key: "predicted_label", label: "Result" },
    { key: "confidence", label: "Confidence", fmt: pct }, { key: "algorithm", label: "Model", fmt: (v, r) => `${v} (${r.vectorizer})` }, { key: "created_at", label: "Date and time", fmt: when }]);
  drawChart("timeline-chart", { type: "bar", data: { labels: timeline.map((r) => r.full_date), datasets: [
    { label: "REAL", backgroundColor: REAL, data: timeline.map((r) => r.real), stack: "s" }, { label: "FAKE", backgroundColor: FAKE, data: timeline.map((r) => r.fake), stack: "s" }] },
    options: { scales: { x: { stacked: true }, y: { stacked: true } } } });
  drawChart("topic-chart", { type: "bar", data: { labels: topics.map((r) => r.topic), datasets: [{ label: "fake rate %", data: topics.map((r) => r.fake_rate_pct) }] },
    options: { indexAxis: "y", scales: { x: { min: 0, max: 100 } } } });
  drawChart("conf-chart", { type: "bar", data: { labels: buckets.map((r) => r.bucket), datasets: [{ label: "predictions", data: buckets.map((r) => r.predictions) }] } });

  $("source-table").innerHTML = table(sources, [{ key: "source", label: "Source" }, { key: "total", label: "Total" }, { key: "fake", label: "Fake" }, { key: "real", label: "Real" }, { key: "fake_rate_pct", label: "Fake %" }]);
  $("model-table").innerHTML = table(models, [
    { key: "algorithm", label: "Algorithm" }, { key: "vectorizer", label: "Features" }, { key: "accuracy", label: "Acc" }, { key: "f1_fake", label: "F1" },
    { key: "predictions_logged", label: "Logged" }, { key: "live_avg_confidence", label: "Avg conf" }, { key: "live_avg_latency_ms", label: "Avg ms" }]);
  $("agreement").textContent = agree.total_pairs ? `Model agreement: ${agree.agreement_pct}% of ${agree.total_pairs} paired predictions (${agree.articles_compared} articles).` : "";
  $("catalog").innerHTML = catalog.map((q) => `<details><summary>${esc(q.name)}</summary><p class="muted">${esc(q.description)}</p><pre>${esc(q.sql)}</pre></details>`).join("");
}
$("refresh").onclick = loadOverview;
loadOverview();

/* ---------------- NLP visualization ---------------- */
const WHY = ["The text exactly as entered.", "Makes News and news count as the same word.", "Removes HTML tags, entities and web links, which are not words.",
  "Keeps the letters a to z and spaces. Apostrophes are joined up first.", "Splits the text into words and drops words of one or two letters.",
  "Removes common words such as the and was, using the scikit-learn list.", "Cuts words to a stem so related forms match. A stem need not be a real word."];
let steps = [], at = 0, full = false;
const count = (o) => Array.isArray(o) ? o.length : wordCount(o);

function view(o) {
  const limit = Array.isArray(o) ? 200 : 2000, cut = full ? o : o.slice(0, limit);
  if (!o.length) return '<p class="muted">Nothing is left at this stage.</p>';
  return (Array.isArray(o) ? cut.map((t) => `<span class="token">${esc(t)}</span>`).join("") : `<pre class="stage-text">${esc(cut)}</pre>`) +
    (o.length > limit ? `<p><button class="ghost more">${full ? "Show less" : "Show all"}</button></p>` : "");
}

function changes(before, after) {
  const list = (title, items) => items.length ? `<h4>${title}</h4>` + view([...new Set(items)]) : "";
  if (at === 4) return list("Short words dropped", before.split(" ").filter((t) => t && t.length <= 2));
  if (at === 5) { const kept = new Set(after); return list("Stop-words removed", before.filter((t) => !kept.has(t))); }
  if (at === 6) return list("Words changed by stemming", before.flatMap((t, i) => t === after[i] ? [] : [`${t} → ${after[i]}`]));
  return before === after ? '<p class="muted">This stage did not change the text.</p>' : "";
}

function showStage() {
  const s = steps[at], before = at ? steps[at - 1].output : null, unit = Array.isArray(s.output) ? "tokens" : "words";
  [...$("nlp-nav").children].forEach((b, i) => b.classList.toggle("on", i === at));
  $("nlp-stage").innerHTML = `<h3>${esc(s.step)}</h3><p>${WHY[at] || esc(s.description)}</p>` +
    (at ? `<div class="grid two"><div><h4>Before (${count(before)} ${Array.isArray(before) ? "tokens" : "words"})</h4>${view(before)}</div><div><h4>After (${count(s.output)} ${unit})</h4>${view(s.output)}</div></div>${changes(before, s.output)}`
      : `<h4>${count(s.output)} words</h4>${view(s.output)}`) +
    (at === steps.length - 1 ? `<h4>Final processed text sent to the vectorizer</h4>${view(s.output.join(" "))}` : "");
  $("nlp-stage").querySelectorAll(".more").forEach((b) => (b.onclick = () => { full = !full; showStage(); }));
  $("nlp-prev").disabled = !at; $("nlp-next").disabled = at === steps.length - 1;
}
const go = (i) => { at = i; full = false; showStage(); };

$("nlp-run").onclick = async () => {
  const text = $("nlp-text").value.trim(), err = $("nlp-error"), btn = $("nlp-run");
  err.hidden = true; $("nlp-result").hidden = true;
  if (!text) { err.textContent = "Enter some text first."; err.hidden = false; return; }
  btn.disabled = $("nlp-text").disabled = $("nlp-copy").disabled = true; btn.textContent = "Processing…";
  try {
    const data = await api("/api/preprocess", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (!Array.isArray(data?.steps) || data.steps.length !== WHY.length) throw new Error("The server sent an unexpected response.");
    steps = data.steps;
    $("nlp-nav").innerHTML = steps.map((s) => `<button class="ghost">${esc(s.step)}</button>`).join("");
    [...$("nlp-nav").children].forEach((b, i) => (b.onclick = () => go(i)));
    go(0); $("nlp-result").hidden = false;
  } catch (e) {
    err.textContent = e instanceof TypeError ? "Could not reach the backend. Check that it is running, then try again." : "Processing failed: " + e.message; err.hidden = false;
  } finally { btn.disabled = $("nlp-text").disabled = $("nlp-copy").disabled = false; btn.textContent = "Show processing steps"; }
};
$("nlp-prev").onclick = () => go(at - 1);
$("nlp-next").onclick = () => go(at + 1);
$("nlp-text").oninput = () => ($("nlp-result").hidden = true);
$("nlp-copy").onclick = () => { $("nlp-text").value = $("text").value; $("nlp-text").oninput(); };

/* ---------------- prediction history ---------------- */
const SIZE = 20;
let page = 1, seq = 0;
function filters() {
  const [sort, order] = $("h-sort").value.split(":");
  const p = new URLSearchParams({ sort, order, tz: -new Date().getTimezoneOffset() });
  for (const [k, id] of [["q", "h-q"], ["label", "h-label"], ["model", "h-model"], ["date_from", "h-from"], ["date_to", "h-to"]]) if ($(id).value) p.set(k, $(id).value);
  return p;
}
function historyError(e) {
  $("h-status").classList.add("error");
  $("h-status").textContent = e instanceof TypeError ? "Could not reach the backend. Check that it is running, then try again." : "Request failed: " + e.message;
}
async function loadHistory() {
  const mine = ++seq, p = filters();
  p.set("page", page); p.set("size", SIZE);
  $("h-status").classList.remove("error"); $("h-status").textContent = "Loading…";
  $("h-prev").disabled = $("h-next").disabled = true;
  try {
    const d = await api("/api/predictions?" + p);
    if (mine !== seq) return;
    const pages = Math.max(1, Math.ceil(d.total / SIZE));
    if (page > pages) { page = pages; return loadHistory(); }
    $("h-status").textContent = `${d.total} matching records. Page ${page} of ${pages}.`;
    $("h-table").innerHTML = !d.total ? '<p class="muted">No predictions match. Change or clear the filters.</p>' : table(d.rows, [
      { key: "prediction_id", label: "ID" }, { key: "text_snippet", label: "Text", wrap: true, fmt: (v) => v.length > 80 ? v.slice(0, 80) + "…" : v },
      { key: "predicted_label", label: "Result" }, { key: "confidence", label: "Confidence", fmt: pct },
      { key: "algorithm", label: "Model", fmt: (v, r) => `${v} (${r.vectorizer})` }, { key: "topic_name", label: "Topic" }, { key: "source_name", label: "Source" },
      { key: "created_at", label: "Date and time", fmt: when }]);
    $("h-table").querySelectorAll("tbody tr, tr").forEach((tr) => {
      const id = tr.querySelector("td")?.textContent;
      if (!id || !d.total) return;
      tr.tabIndex = 0; tr.className = "pick"; tr.title = "View details";
      tr.onclick = () => showDetail(id);
      tr.onkeydown = (e) => e.key === "Enter" && showDetail(id);
    });
    $("h-prev").disabled = page <= 1; $("h-next").disabled = page >= pages;
  } catch (e) { if (mine === seq) { $("h-table").innerHTML = ""; historyError(e); } }
}
async function showDetail(id) {
  try {
    const r = await api("/api/predictions/" + encodeURIComponent(id));
    const rows = [["Result", r.predicted_label], ["Confidence", pct(r.confidence)], ["Probability of fake", pct(r.fake_probability)], ["Model", `${r.algorithm} (${r.vectorizer})`],
      ["Topic", r.topic_name], ["Source", r.source_name], ["Words", r.word_count], ["Processing time", r.processing_time_ms + " ms"], ["Date and time", when(r.created_at)]];
    $("h-detail").innerHTML = `<h3>Prediction ${esc(r.prediction_id)}</h3><p>${esc(r.text_snippet)}</p><p class="muted">Only the first 200 characters are stored.</p>` +
      rows.map(([k, v]) => `<p><b>${k}:</b> ${esc(v)}</p>`).join("");
    $("h-dialog").showModal();
  } catch (e) { historyError(e); }
}
const restart = () => { page = 1; loadHistory(); };
let timer;
$("h-q").oninput = () => { clearTimeout(timer); timer = setTimeout(restart, 300); };
["h-label", "h-model", "h-from", "h-to", "h-sort"].forEach((id) => ($(id).onchange = restart));
$("h-clear").onclick = () => { ["h-q", "h-label", "h-model", "h-from", "h-to"].forEach((id) => ($(id).value = "")); $("h-sort").value = "date:desc"; restart(); };
$("h-prev").onclick = () => { page--; loadHistory(); };
$("h-next").onclick = () => { page++; loadHistory(); };
$("h-export").onclick = async () => {
  try {
    const r = await fetch(API + "/api/predictions/export?" + filters());
    if (!r.ok) throw new Error(r.statusText);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await r.blob()); a.download = "truthlens_predictions.csv"; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (e) { historyError(e); }
};

/* ---------------- system status ---------------- */
let checking = false;
async function checkStatus() {
  if (checking) return;
  checking = true; $("sys-refresh").disabled = true;
  let h = null;
  try {
    const r = await fetch(API + "/api/health", { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (r.ok) h = await r.json();
  } catch (_) {}
  // null means unknown: without an answer from the backend, nothing else can be checked.
  const parts = [["Backend", !!h], ["Database", h ? h.database === true : null], ["ML models", h ? h.models_loaded === true : null], ["Prediction API", h ? h.prediction_ready === true : null]];
  const ok = parts.every(([, v]) => v);
  $("sys-list").innerHTML = parts.map(([n, v]) => `<li><span>${n}</span><b class="${v ? "up" : v === null ? "" : "down"}">${v ? (n === "Prediction API" ? "Ready" : "Operational") : v === null ? "Unknown" : "Unavailable"}</b></li>`).join("");
  $("sys-summary").textContent = ok ? "● System operational" : "▲ System problem";
  $("sys-summary").className = ok ? "up" : "down";
  $("sys-message").textContent = !h ? "Cannot reach the backend. Check that the server is still running."
    : h.database !== true ? "The database cannot be read. Check the warehouse file, then restart the backend."
    : h.models_loaded !== true ? "Not all four models are loaded. Back up backend/artifacts before restarting: a restart retrains the models if a file is missing." : "";
  if (ok) $("sys-last").textContent = "Last successful check: " + new Date().toLocaleTimeString();
  checking = false; $("sys-refresh").disabled = false;
}
$("sys-refresh").onclick = checkStatus;
checkStatus();
setInterval(() => document.hidden || checkStatus(), 60000);
["d-period", "d-from", "d-to", "d-model", "d-label"].forEach((id) => ($(id).onchange = () => {
  document.querySelectorAll(".d-custom").forEach((el) => (el.hidden = $("d-period").value !== "custom"));
  loadOverview();
}));
$("d-clear").onclick = () => { $("d-period").value = "all"; ["d-from", "d-to", "d-model", "d-label"].forEach((id) => ($(id).value = "")); $("d-period").onchange(); };

/* ---------------- first-time help ---------------- */
// [tab, title, text]; the same text serves the tour and the "?" help.
const GUIDE = [
  ["overview", "Overview", "See totals, charts and recent activity from saved predictions. Use the filters to narrow by date, model or result."],
  ["detector", "News Analyzer", "Paste a full paragraph of English news, or load an example, then press Analyze. Analyze saves to history. Confidence is not proof of truth."],
  ["nlp", "NLP Visualization", "Press Show processing steps to see how text is cleaned before the models read it. Nothing is saved here."],
  ["history", "Prediction History", "Search, filter and sort saved predictions. Select a row for details, or export the matching records as CSV."],
  ["evaluation", "Model Evaluation", "Compare accuracy, precision, recall and F1 on the test data. These scores do not guarantee the same results on new articles."],
];
function showHelp(tab) { $("help").open = false; $("help-text").textContent = (GUIDE.find((g) => g[0] === tab) || GUIDE[0])[2]; }
let stop = 0;
const openTab = (tab) => document.querySelector(`.tab[data-tab="${tab}"]`).click();
const seen = () => { try { localStorage.setItem("truthlens-tour", "done"); } catch (_) {} };
function showStop(i) {
  stop = i;
  const [tab, title, text] = GUIDE[i];
  openTab(tab);
  $("tour").hidden = false;
  $("tour-count").textContent = `Step ${i + 1} of ${GUIDE.length}`;
  $("tour-title").textContent = title; $("tour-text").textContent = text;
  $("tour-back").disabled = !i;
  $("tour-next").textContent = i === GUIDE.length - 1 ? "Finish" : "Next";
  $("tour-next").focus();
}
function endTour() { $("tour").hidden = true; seen(); openTab("overview"); }
$("tour-start").onclick = () => { $("welcome").close("tour"); seen(); showStop(0); };
$("tour-skip").onclick = () => $("welcome").close();
$("welcome").onclose = seen;                       // Skip button or Escape
$("tour-next").onclick = () => (stop === GUIDE.length - 1 ? endTour() : showStop(stop + 1));
$("tour-back").onclick = () => showStop(stop - 1);
$("tour-end").onclick = endTour;
$("tour-restart").onclick = () => showStop(0);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("tour").hidden) endTour(); });
showHelp("overview");
try { if (!localStorage.getItem("truthlens-tour")) $("welcome").showModal(); } catch (_) {}
