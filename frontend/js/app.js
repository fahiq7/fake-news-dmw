/* Vanilla JS front-end. All dynamic values are inserted via esc() to avoid XSS. */
const API = "";                       // same origin (FastAPI serves this folder)
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v * 100).toFixed(1) + "%";
const charts = {};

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
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), { ...config, options: { responsive: true, maintainAspectRatio: false, ...(config.options || {}) } });
}

function table(rows, cols) {
  if (!rows.length) return '<p class="muted">No data yet. Analyze some articles or run the seed script.</p>';
  const head = cols.map((c) => `<th>${esc(c.label)}</th>`).join("");
  const body = rows.map((r) => "<tr>" + cols.map((c) => `<td class="${c.wrap ? "wrap" : ""}">${esc(c.fmt ? c.fmt(r[c.key], r) : r[c.key])}</td>`).join("") + "</tr>").join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

/* ---------------- tabs ---------------- */
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === b.dataset.tab));
  if (b.dataset.tab === "evaluation") loadEvaluation();
  if (b.dataset.tab === "warehouse") loadWarehouse();
}));

/* ---------------- 1. detector ---------------- */
const SAMPLES = {
  fake: "SHOCKING: secret leaked memo EXPOSES the truth they are hiding from you!!! Share before they delete this!",
  real: "The health department published results of a clinical trial and recommended seasonal vaccination, officials said on Monday.",
};
$("sample-fake").onclick = () => ($("text").value = SAMPLES.fake);
$("sample-real").onclick = () => ($("text").value = SAMPLES.real);

function termChips(terms, cls) {
  return terms.length ? `<div class="chips">${terms.map((t) => `<span class="chip ${cls}" title="contribution ${t.weight}">${esc(t.term)}</span>`).join("")}</div>` : '<p class="muted">none</p>';
}

function renderPrediction(r) {
  return `<div class="card">
    <h3>${esc(r.model_label)} <span class="muted">· ${esc(r.vectorizer.toUpperCase())}</span></h3>
    <span class="badge ${esc(r.label)}">${esc(r.label)}</span> <span class="muted">confidence ${pct(r.confidence)}</span>
    <div class="bar" title="fake probability"><i style="width:${(r.fake_probability * 100).toFixed(1)}%"></i></div>
    <div class="muted">P(fake) ${pct(r.fake_probability)} · P(real) ${pct(r.real_probability)} · ${r.processing_time_ms} ms${r.warehouse_id ? " · logged #" + esc(r.warehouse_id) : ""}</div>
    <h4 class="fake">Terms pushing towards FAKE</h4>${termChips(r.top_fake_terms, "fake")}
    <h4 class="real">Terms pushing towards REAL</h4>${termChips(r.top_real_terms, "real")}</div>`;
}

function renderStep(s) {
  const out = Array.isArray(s.output) ? s.output.map((t) => `<span class="token">${esc(t)}</span>`).join("") : `<code>${esc(s.output)}</code>`;
  return `<div class="step"><b>${esc(s.step)} <span class="muted">— ${esc(s.description)}</span></b>${out}</div>`;
}

$("analyze").onclick = async () => {
  const btn = $("analyze"), err = $("error");
  err.hidden = true;
  const text = $("text").value.trim();
  if (text.length < 10) { err.textContent = "Please enter at least 10 characters."; err.hidden = false; return; }
  btn.disabled = true; btn.textContent = "Analyzing…";
  try {
    const data = await api("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model: $("model").value, vectorizer: $("vectorizer").value,
        topic: $("topic").value.trim() || null, source: $("source").value.trim() || null }),
    });
    $("result").hidden = false;
    $("warn").hidden = !data.warning; $("warn").textContent = data.warning || "";
    $("predictions").innerHTML = data.results.map(renderPrediction).join("") +
      (data.models_agree !== null ? `<div class="card"><h3>Model agreement</h3><span class="badge ${data.models_agree ? "REAL" : "FAKE"}">${data.models_agree ? "Models agree" : "Models disagree"}</span></div>` : "");
    $("lexical").innerHTML = Object.entries(data.lexical_features).map(([k, v]) => `<div><b>${esc(v)}</b><span>${esc(k.replace(/_/g, " "))}</span></div>`).join("");
    $("steps").innerHTML = data.preprocessing_steps.map(renderStep).join("");
  } catch (e) { err.textContent = "Error: " + e.message; err.hidden = false; }
  finally { btn.disabled = false; btn.textContent = "Analyze"; }
};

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

/* ---------------- 3. warehouse ---------------- */
async function loadWarehouse() {
  const [sum, timeline, topics, sources, models, recent, buckets, agree, catalog] = await Promise.all(
    ["summary", "timeline", "by_topic", "by_source", "model_comparison", "recent", "confidence_buckets", "model_agreement"].map((n) => api("/api/analytics/" + n))
      .concat([api("/api/analytics/catalog")]));
  const kpi = (v, l) => `<div class="kpi"><b>${esc(v)}</b><span>${esc(l)}</span></div>`;
  $("kpis").innerHTML = kpi(sum.total_predictions, "predictions logged") + kpi(sum.unique_articles, "unique articles") +
    kpi(sum.fake_predictions, "predicted FAKE") + kpi(sum.real_predictions, "predicted REAL") +
    kpi(sum.fake_rate_pct + "%", "fake rate") + kpi(sum.avg_latency_ms + " ms", "avg latency");

  drawChart("timeline-chart", { type: "bar", data: { labels: timeline.map((r) => r.full_date), datasets: [
    { label: "REAL", data: timeline.map((r) => r.real), stack: "s" }, { label: "FAKE", data: timeline.map((r) => r.fake), stack: "s" }] },
    options: { scales: { x: { stacked: true }, y: { stacked: true } } } });
  drawChart("topic-chart", { type: "bar", data: { labels: topics.map((r) => r.topic), datasets: [{ label: "fake rate %", data: topics.map((r) => r.fake_rate_pct) }] },
    options: { indexAxis: "y", scales: { x: { min: 0, max: 100 } } } });
  drawChart("conf-chart", { type: "bar", data: { labels: buckets.map((r) => r.bucket), datasets: [{ label: "predictions", data: buckets.map((r) => r.predictions) }] } });

  $("source-table").innerHTML = table(sources, [{ key: "source", label: "Source" }, { key: "total", label: "Total" }, { key: "fake", label: "Fake" }, { key: "real", label: "Real" }, { key: "fake_rate_pct", label: "Fake %" }]);
  $("model-table").innerHTML = table(models, [
    { key: "algorithm", label: "Algorithm" }, { key: "vectorizer", label: "Features" }, { key: "accuracy", label: "Acc" }, { key: "f1_fake", label: "F1" },
    { key: "predictions_logged", label: "Logged" }, { key: "live_avg_confidence", label: "Avg conf" }, { key: "live_avg_latency_ms", label: "Avg ms" }]);
  $("agreement").textContent = agree.total_pairs ? `Model agreement: ${agree.agreement_pct}% of ${agree.total_pairs} paired predictions (${agree.articles_compared} articles).` : "";
  $("recent-table").innerHTML = table(recent, [{ key: "created_at", label: "Time" }, { key: "text_snippet", label: "Snippet", wrap: true }, { key: "predicted_label", label: "Label" },
    { key: "confidence", label: "Conf" }, { key: "algorithm", label: "Model" }, { key: "topic", label: "Topic" }, { key: "source", label: "Source" }]);
  $("catalog").innerHTML = catalog.map((q) => `<details><summary>${esc(q.name)}</summary><p class="muted">${esc(q.description)}</p><pre>${esc(q.sql)}</pre></details>`).join("");
}
$("refresh").onclick = () => loadWarehouse().catch((e) => alert(e.message));
