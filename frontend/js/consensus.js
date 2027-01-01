// Shows the consensus verdict above the per-model results.
const realFetch = window.fetch;
window.fetch = async (url, opts) => {
  const res = await realFetch(url, opts);
  if (String(url).includes("/api/predict") && opts?.method === "POST" && res.ok) {
    res.clone().json().then(({ consensus: c }) => {
      let box = document.getElementById("consensus");
      if (!box) {
        box = document.createElement("div");
        box.id = "consensus";
        box.setAttribute("role", "status");
        (document.querySelector("main") || document.body).prepend(box);
      }
      const colour = c.status.startsWith("UNCERTAIN") ? "#d97706" : c.status.endsWith("REAL") ? "#16a34a" : "#dc2626";
      box.style.cssText = `border:2px solid ${colour};border-radius:8px;padding:12px;margin:12px 0`;
      const add = (tag, text) => box.appendChild(Object.assign(document.createElement(tag), { textContent: text }));
      box.replaceChildren();
      add("h2", c.status);
      c.reasons.forEach(r => add("p", r));
      c.models.forEach(m => add("p", `${m.name}: ${m.label} ${(m.confidence * 100).toFixed(1)}% | towards FAKE: ${m.top_fake_terms.slice(0, 4).map(t => t.term).join(", ")} | towards REAL: ${m.top_real_terms.slice(0, 4).map(t => t.term).join(", ")}`));
      add("small", "A model estimate, not a fact check.");
      box.scrollIntoView();
    });
  }
  return res;
};
