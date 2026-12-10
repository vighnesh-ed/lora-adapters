/* Shared script for the project website (served from /static/site.js).
   Renders the header and footer, keeps the server status indicator up to date, and runs the
   page-specific code for the Home, Playground and Domains pages. Uses only the endpoints in API.md. */
(function () {
  "use strict";

  // ------------------------------------------------------------------------------ constants

  const PAGES = [
    { id: "index", label: "Home", href: "/" },
    { id: "playground", label: "Playground", href: "/playground.html" },
    { id: "domains", label: "Domains", href: "/domains.html" },
    { id: "results", label: "Results", href: "/results.html" },
    { id: "developers", label: "Developers", href: "/developers.html" },
    { id: "about", label: "About", href: "/about.html" },
  ];

  const DOMAIN_INFO = {
    programming: {
      source: "Magicoder-OSS-Instruct-75K",
      text: "Coding problems and their worked solutions.",
      example: "How do I reverse a string in Python?",
    },
    cybersecurity: {
      source: "Threat-intelligence archive (MITRE ATT&CK)",
      text: "Attack techniques, threat actors and mitigations.",
      example: "How can a company detect and respond to a ransomware attack?",
    },
    healthcare: {
      source: "MedQuAD",
      text: "Medical questions about conditions, symptoms and treatment.",
      example: "What are the symptoms of anemia?",
    },
    finance: {
      source: "FinGPT FiQA",
      text: "Personal finance, saving and investing questions.",
      example: "Should I pay off my car loan early or invest?",
    },
  };
  const BUILT_IN = Object.keys(DOMAIN_INFO);

  const EXAMPLES = [
    { kind: "Programming", q: DOMAIN_INFO.programming.example },
    { kind: "Cybersecurity", q: DOMAIN_INFO.cybersecurity.example },
    { kind: "Healthcare", q: DOMAIN_INFO.healthcare.example },
    { kind: "Finance", q: DOMAIN_INFO.finance.example },
    { kind: "Mixed", pair: "Programming + cybersecurity", q: "Write a Python script that detects port scans in a firewall log." },
    { kind: "Mixed", pair: "Healthcare + finance", q: "How should I budget for the ongoing cost of managing type 2 diabetes?" },
  ];

  const PATH_TEXT = {
    single: "The router chose one adapter.",
    mixed: "Several adapters were blended into one model.",
    top1: "Only the most similar adapter was used (top-1 method).",
    "top1-fallback": "A blend was replaced by the top adapter, whose weight was above the fallback threshold.",
    base: "No domain was available, so the base model answered.",
    "base-fallback": "Mixing failed, so the base model answered.",
  };

  const METHODS = [
    { id: "sparsemax", label: "Sparsemax" },
    { id: "softmax", label: "Softmax" },
    { id: "top1", label: "Top-1" },
    { id: "uniform", label: "Uniform" },
  ];

  const NAME_RE = /^[a-z][a-z0-9_]{1,31}$/;
  const RESERVED = new Set(["test", "default", "combined", "linear_fusion_tmp"]);
  const MAX_UPLOAD_MB = 50;

  // ------------------------------------------------------------------------------ helpers

  const SVG_OPEN = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">';
  const ICON = {
    check: SVG_OPEN + '<path d="M3.5 8.4l2.9 2.9 6.1-6.6"/></svg>',
    arrow: SVG_OPEN + '<path d="M3 8h10M9 4l4 4-4 4"/></svg>',
    download: SVG_OPEN + '<path d="M8 2.5v8M4.6 7.4L8 10.8l3.4-3.4M3.2 13.5h9.6"/></svg>',
    upload: SVG_OPEN + '<path d="M8 13.5v-8M4.6 8.6L8 5.2l3.4 3.4M3.2 2.5h9.6"/></svg>',
    trash: SVG_OPEN + '<path d="M3 4.5h10M6.4 4.5V3h3.2v1.5M4.6 4.5l.6 8.5h5.6l.6-8.5"/></svg>',
    plus: SVG_OPEN + '<path d="M8 3v10M3 8h10"/></svg>',
    close: SVG_OPEN + '<path d="M4 4l8 8M12 4l-8 8"/></svg>',
    external: SVG_OPEN + '<path d="M6 3H3v10h10v-3M9 3h4v4M13 3L7 9"/></svg>',
  };

  function brandMark() {
    let lines = "";
    for (let i = 0; i <= 10; i++) {
      const a = Math.PI * i / 10;
      const x0 = 11 + 2.6 * Math.cos(a), y0 = 19 - 2.6 * Math.sin(a);
      const r = i % 2 ? 7.5 : 10;
      const x1 = 11 + r * Math.cos(a), y1 = 19 - r * Math.sin(a);
      lines += `<line x1="${x0.toFixed(2)}" y1="${y0.toFixed(2)}" x2="${x1.toFixed(2)}" y2="${y1.toFixed(2)}"/>`;
    }
    return `<svg viewBox="0 0 22 22" fill="none" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" aria-hidden="true">${lines}</svg>`;
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $$(sel, root) { return Array.from((root || document).querySelectorAll(sel)); }

  function cap(s) { s = String(s || ""); return s.charAt(0).toUpperCase() + s.slice(1); }

  function fmtInt(n) { return n == null ? "-" : Number(n).toLocaleString("en-US"); }

  function fmtMs(ms) {
    if (ms == null || isNaN(ms)) return "-";
    return ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms";
  }

  function fmtDuration(s) {
    if (s == null || isNaN(s)) return "";
    s = Math.max(0, Math.round(s));
    const m = Math.floor(s / 60), r = s % 60;
    return m ? `${m} min ${String(r).padStart(2, "0")} s` : `${r} s`;
  }

  function fmtSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return Math.round(bytes / 1024).toLocaleString("en-US") + " KB";
    return (bytes / 1024 / 1024).toFixed(1) + " MB";
  }

  class ApiError extends Error {
    constructor(message, status, body) { super(message); this.status = status; this.body = body; }
  }

  function errorMessage(status, body) {
    const d = body && typeof body === "object" ? body.detail : body;
    if (typeof d === "string" && d) return cap(d) + (/[.!?]$/.test(d) ? "" : ".");
    if (Array.isArray(d)) {
      return d.map((e) => {
        const where = Array.isArray(e.loc) ? e.loc.filter((x) => x !== "body").join(" ") : "";
        return (where ? cap(where) + ": " : "") + (e.msg || "invalid value");
      }).join("; ") + ".";
    }
    if (d && typeof d === "object") {
      if (d.error && d.detail) return cap(d.error) + ": " + d.detail;
      if (d.error) return cap(d.error) + ".";
    }
    if (status === 413) return "The file is too large for the server.";
    if (status >= 500) return "The server ran into an error (" + status + "). Check the server console.";
    return "The request failed (" + status + ").";
  }

  async function api(path, opts) {
    let res;
    try {
      res = await fetch(path, Object.assign({ headers: { Accept: "application/json" } }, opts || {}));
    } catch (e) {
      throw new ApiError("Cannot reach the server. Check that it is running, then try again.", 0, null);
    }
    const text = await res.text();
    let body = null;
    if (text) { try { body = JSON.parse(text); } catch (e) { body = text; } }
    if (!res.ok) throw new ApiError(errorMessage(res.status, body), res.status, body);
    return body;
  }

  function notice(kind, title, html) {
    return `<div class="notice ${kind === "error" ? "is-error" : ""} fade-in" role="${kind === "error" ? "alert" : "status"}">
      <div class="notice-title">${esc(title)}</div>${html ? `<div class="muted">${html}</div>` : ""}</div>`;
  }

  // ------------------------------------------------------------------------------ chrome

  function renderChrome() {
    const page = document.body.dataset.page;
    const header = $("#site-header");
    if (header) {
      header.className = "site-header";
      header.innerHTML = `<div class="wrap">
        <a class="brand" href="/" aria-label="Home">${brandMark()}<span>Adaptive LoRA Routing</span></a>
        <nav class="nav" aria-label="Main">${PAGES.map((p) =>
          `<a href="${p.href}"${p.id === page ? ' class="is-active" aria-current="page"' : ""}>${p.label}</a>`).join("")}</nav>
        <div class="status" id="server-status" title="Server status"><span class="status-dot"></span><span class="status-text">Checking server</span></div>
      </div>`;
    }
    const footer = $("#site-footer");
    if (footer) {
      footer.className = "site-footer";
      footer.innerHTML = `<div class="wrap">
          <div>
            <div class="footer-title">Adaptive Semantic Routing of LoRA Adapters for Multi-Domain Small Language Models</div>
            <p class="meta mt-16">Group TY-CS-L-08 &middot; Department of Computer Engineering<br>Vishwakarma Institute of Technology, Pune</p>
          </div>
          <div><h4>Product</h4><ul>
            <li><a href="/playground.html">Playground</a></li>
            <li><a href="/domains.html">Domains</a></li>
            <li><a href="/results.html">Results</a></li>
          </ul></div>
          <div><h4>Developers</h4><ul>
            <li><a href="/developers.html">API reference</a></li>
            <li><a href="/developers.html#ask">Ask endpoint</a></li>
            <li><a href="/developers.html#add-domain">Upload a domain</a></li>
          </ul></div>
          <div><h4>Project</h4><ul>
            <li><a href="/about.html">About</a></li>
            <li><a href="/about.html#team">Team</a></li>
            <li><a href="/results.html#limitations">Limitations</a></li>
          </ul></div>
        </div>
        <div class="footer-base"><div class="wrap">
          <span>Qwen2.5-0.5B-Instruct &middot; LoRA adapters &middot; MiniLM router</span>
          <span>Semester 5 project, 2026</span>
        </div></div>`;
    }
  }

  let health = null;
  async function refreshHealth() {
    const el = $("#server-status");
    if (!el) return null;
    const text = $(".status-text", el);
    try {
      health = await api("/health");
      const jobs = (health.active_jobs || []).length;
      el.classList.add("is-online");
      el.classList.toggle("is-busy", jobs > 0);
      text.textContent = jobs
        ? `Online, training ${jobs} domain${jobs > 1 ? "s" : ""}`
        : `Online · ${health.domains.length} domains · ${health.device === "cuda" ? "GPU" : "CPU"}`;
      el.title = `${health.base_model} on ${health.device}`;
    } catch (e) {
      health = null;
      el.classList.remove("is-online", "is-busy");
      text.textContent = "Server offline";
      el.title = e.message;
    }
    document.dispatchEvent(new CustomEvent("health", { detail: health }));
    return health;
  }

  // ------------------------------------------------------------------------------ shared renderers

  function weightBars(weights, opts) {
    opts = opts || {};
    const active = new Set(opts.active || []);
    const entries = Object.entries(weights || {}).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    const top = entries.length ? entries[0][1] : 0;
    return `<div class="weights">${entries.map(([d, w]) => {
      const isTop = w > 0 && w === top;
      const zero = !(w > 0);
      const tag = opts.active ? (active.has(d) ? "active" : "inactive") : "";
      return `<div class="wrow${isTop ? " is-top" : ""}${zero ? " is-zero" : ""}">
        <div class="wname">${esc(d)}${tag ? `<span class="tag">${tag}</span>` : ""}</div>
        <div class="wtrack"><div class="wfill" data-w="${Math.max(0, Math.min(1, w))}"></div></div>
        <div class="wval">${Number(w).toFixed(3)}</div></div>`;
    }).join("")}</div>`;
  }

  function animateBars(root) {
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $$(".wfill", root).forEach((f) => { f.style.width = (parseFloat(f.dataset.w) * 100).toFixed(1) + "%"; });
    }));
  }

  function domainMeta(d) {
    const info = DOMAIN_INFO[d.name];
    const parts = [];
    if (d.n_train_rows != null) parts.push(`${fmtInt(d.n_train_rows)} training rows`);
    parts.push(d.added_via_api ? "Custom" : "Built-in");
    if (!d.routable) parts.push("Not routable");
    return { line: parts.join(" · "), source: info ? info.source : (d.added_via_api ? "Uploaded dataset" : null) };
  }

  function answerHtml(text) {
    const parts = String(text || "").split("```");
    return parts.map((seg, i) => {
      if (i % 2 === 1) {
        const nl = seg.indexOf("\n");
        const body = nl >= 0 && /^[\w+#.-]*$/.test(seg.slice(0, nl).trim()) ? seg.slice(nl + 1) : seg;
        return `<pre>${esc(body.replace(/\n$/, ""))}</pre>`;
      }
      return esc(seg).replace(/`([^`\n]+)`/g, "<code>$1</code>");
    }).join("");
  }

  // ------------------------------------------------------------------------------ home

  function initHome() {
    const bars = $("#hero-bars");
    if (bars) {
      bars.innerHTML = weightBars({ cybersecurity: 0.4919, finance: 0.0, healthcare: 0.0, programming: 0.5081 },
        { active: ["cybersecurity", "programming"] });
      animateBars(bars);
    }
    const grid = $("#domain-preview");
    if (!grid) return;
    const render = (list) => {
      grid.innerHTML = list.map((d) => {
        const m = domainMeta(d);
        const info = DOMAIN_INFO[d.name];
        return `<a class="card compact" href="/playground.html?q=${encodeURIComponent(info ? info.example : "")}">
          <h3 class="card-title caps">${esc(d.name)}</h3>
          <div class="meta card-meta">${esc(m.line)}</div>
          <p class="card-text">${esc(info ? info.text : "Added through the domain upload.")}</p>
          <div class="card-foot"><span class="meta">${esc(m.source || "")}</span>
            <span class="icon-btn" aria-hidden="true">${ICON.arrow}</span></div></a>`;
      }).join("");
    };
    render(BUILT_IN.slice().sort().map((name) => ({ name, n_train_rows: 1500, added_via_api: false, routable: true })));
    api("/domains").then((r) => render(r.domains)).catch(() => {});
  }

  // ------------------------------------------------------------------------------ playground

  function initPlayground() {
    const form = $("#ask-form");
    const box = $("#query");
    const btn = $("#ask-btn");
    const out = $("#result");
    const examples = $("#examples");
    const seg = $("#method");
    let method = null;
    let busy = false;

    examples.innerHTML = EXAMPLES.map((e, i) => `
      <button type="button" class="card selectable compact" data-i="${i}" aria-pressed="false">
        <span class="meta">${esc(e.kind)}${e.pair ? " · " + esc(e.pair) : ""}</span>
        <span class="card-title mt-8" style="display:block">${esc(e.q)}</span>
        <span class="card-foot"><span class="icon-btn outline" data-check>${ICON.check}</span></span>
      </button>`).join("");

    function select(i) {
      $$(".selectable", examples).forEach((c) => {
        const on = String(c.dataset.i) === String(i);
        c.classList.toggle("is-selected", on);
        c.setAttribute("aria-pressed", on ? "true" : "false");
        $("[data-check]", c).classList.toggle("is-on", on);
      });
    }

    examples.addEventListener("click", (ev) => {
      const card = ev.target.closest(".selectable");
      if (!card) return;
      box.value = EXAMPLES[card.dataset.i].q;
      select(card.dataset.i);
      box.focus();
    });
    box.addEventListener("input", () => {
      const i = EXAMPLES.findIndex((e) => e.q === box.value.trim());
      select(i >= 0 ? i : -1);
    });

    seg.innerHTML = METHODS.map((m) => `<button type="button" data-m="${m.id}">${m.label}</button>`).join("");
    function setMethod(m) {
      method = m;
      $$("button", seg).forEach((b) => b.classList.toggle("is-on", b.dataset.m === m));
    }
    setMethod("sparsemax");
    seg.addEventListener("click", (ev) => {
      const b = ev.target.closest("button[data-m]");
      if (b) setMethod(b.dataset.m);
    });
    document.addEventListener("health", (ev) => {
      const h = ev.detail;
      if (h && !seg.dataset.touched && METHODS.some((m) => m.id === h.default_method)) setMethod(h.default_method);
    }, { once: true });
    seg.addEventListener("click", () => { seg.dataset.touched = "1"; });

    const params = new URLSearchParams(location.search);
    if (params.get("q")) {
      box.value = params.get("q");
      const i = EXAMPLES.findIndex((e) => e.q === box.value);
      select(i);
    }

    box.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); form.requestSubmit(); }
    });

    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (busy) return;
      const query = box.value.trim();
      if (!query) {
        out.innerHTML = notice("error", "Enter a question first", "Type a question or pick one of the examples.");
        box.focus();
        return;
      }
      busy = true;
      btn.disabled = true;
      btn.querySelector("span").textContent = "Asking";
      const t0 = performance.now();
      out.innerHTML = `<div class="stack fade-in" aria-live="polite">
        <div class="eyebrow">Working</div>
        <p class="h3">Routing the question and generating the answer</p>
        <div class="progress is-indeterminate"><span></span></div>
        <p class="meta" id="elapsed">0.0 s elapsed. The first answer after a pause can take longer while the GPU warms up.</p></div>`;
      const timer = setInterval(() => {
        const e = $("#elapsed");
        if (e) e.firstChild.textContent = ((performance.now() - t0) / 1000).toFixed(1) + " s elapsed. The first answer after a pause can take longer while the GPU warms up.";
      }, 100);
      try {
        const body = { query, method, max_new_tokens: parseInt($("#max-tokens").value, 10) || 256 };
        const r = await api("/ask", { method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body) });
        renderAnswer(r);
      } catch (e) {
        out.innerHTML = notice("error", "The question could not be answered", esc(e.message));
      } finally {
        clearInterval(timer);
        busy = false;
        btn.disabled = false;
        btn.querySelector("span").textContent = "Ask";
      }
    });

    function renderAnswer(r) {
      const lat = r.latency_ms || {};
      const perTok = r.new_tokens ? lat.generation / r.new_tokens : null;
      const active = r.active_adapters || [];
      out.innerHTML = `<div class="stack-lg fade-in">
        <div class="stack-sm">
          <div class="divider-title"><span class="eyebrow">Answer</span>
            <span class="meta">${fmtInt(r.new_tokens)} tokens${r.truncated ? " · stopped at the token limit" : ""}</span></div>
          <div class="answer">${answerHtml(r.answer)}</div>
          ${r.truncated ? '<p class="meta">The answer reached the maximum length and was cut off. Raise the token limit to see more.</p>' : ""}
        </div>
        <div class="stack-sm">
          <div class="divider-title"><span class="eyebrow">Routing weights</span>
            <span class="meta">${esc(cap(r.routing_method))}, temperature ${esc(r.temperature)}</span></div>
          <div id="bars">${weightBars(r.routing_weights, { active })}</div>
        </div>
        <dl class="kv">
          <div><dt>Active adapters</dt><dd class="caps">${active.length ? esc(active.join(", ")) : "None (base model)"}</dd></div>
          <div><dt>Routing path</dt><dd>${esc(r.path)}</dd></div>
          <div><dt>Routing method</dt><dd>${esc(cap(r.routing_method))} &middot; T = ${esc(r.temperature)}</dd></div>
          <div><dt>Total latency</dt><dd class="num">${fmtMs(lat.total)}</dd></div>
          <div><dt>Routing / generation</dt><dd class="num">${fmtMs(lat.routing)} / ${fmtMs(lat.generation)}</dd></div>
          <div><dt>Time per token</dt><dd class="num">${perTok ? perTok.toFixed(1) + " ms" : "-"}${lat.queue_wait > 1 ? ` &middot; waited ${fmtMs(lat.queue_wait)}` : ""}</dd></div>
        </dl>
        <p class="meta">${esc(PATH_TEXT[r.path] || "")}${r.note ? " " + esc(cap(r.note)) + "." : ""}</p>
      </div>`;
      animateBars(out);
    }
  }

  // ------------------------------------------------------------------------------ domains

  function initDomains() {
    const grid = $("#domain-grid");
    const settings = $("#routing-settings");
    const form = $("#upload-form");
    const nameIn = $("#domain-name");
    const nameHint = $("#name-hint");
    const drop = $("#dropzone");
    const fileIn = $("#file");
    const submit = $("#upload-btn");
    const feedback = $("#upload-feedback");
    const progressBox = $("#job-progress");
    let domains = [];
    let file = null;
    let sampleQuery = null;
    let tracking = null;
    let highlight = null;

    async function loadDomains() {
      try {
        const r = await api("/domains");
        domains = r.domains;
        renderGrid(r);
        renderSettings(r.routing);
        if (!tracking && r.pending_jobs && r.pending_jobs.length) track(r.pending_jobs[0].job_id, r.pending_jobs[0].domain);
      } catch (e) {
        grid.innerHTML = `<div style="grid-column:1/-1">${notice("error", "Domains could not be loaded", esc(e.message))}</div>`;
      }
    }

    function renderSettings(s) {
      if (!settings || !s) return;
      settings.innerHTML = `
        <div><dt>Default routing</dt><dd>${esc(cap(s.default_method))}, T = ${esc(s.temperature)}</dd></div>
        <div><dt>Top-1 fallback</dt><dd>${s.fallback_threshold == null ? "Off" : "Weight ≥ " + esc(s.fallback_threshold)}</dd></div>
        <div><dt>Embedder</dt><dd>${esc(s.embedder)}</dd></div>
        <div><dt>Centroids</dt><dd>${esc(s.centroids)}</dd></div>`;
    }

    function renderGrid(r) {
      const pending = (r.pending_jobs || []).filter((j) => !domains.some((d) => d.name === j.domain));
      const cards = domains.map((d) => {
        const m = domainMeta(d);
        const info = DOMAIN_INFO[d.name];
        const isNew = highlight === d.name;
        const ask = `/playground.html${info ? "?q=" + encodeURIComponent(info.example) : ""}`;
        return `<article class="card tall${isNew ? " is-new fade-in" : ""}" data-name="${esc(d.name)}">
          <h3 class="card-title lg caps">${esc(d.name)}</h3>
          <div class="meta card-meta">${esc(m.line)}</div>
          ${m.source ? `<div class="meta">Source: ${esc(m.source)}</div>` : ""}
          <p class="card-text">${esc(info ? info.text : (d.trained_at ? "Trained " + new Date(d.trained_at).toLocaleString() + (d.train_wall_clock_s ? " in " + fmtDuration(d.train_wall_clock_s) : "") + "." : "Added through the domain upload."))}</p>
          <div class="card-foot" data-foot>
            ${isNew ? `<span class="icon-btn is-on" title="Just added">${ICON.check}</span>` : ""}
            <a class="icon-btn" href="${ask}" title="Ask a question" aria-label="Ask a ${esc(d.name)} question in the playground">${ICON.arrow}</a>
            ${d.added_via_api ? `<button type="button" class="icon-btn outline" data-delete="${esc(d.name)}" title="Delete domain" aria-label="Delete ${esc(d.name)}">${ICON.trash}</button>` : ""}
          </div></article>`;
      });
      const jobs = pending.map((j) => `<article class="card tall" data-job="${esc(j.job_id)}">
          <h3 class="card-title lg caps">${esc(j.domain)}</h3>
          <div class="meta card-meta">Custom &middot; ${esc(j.state === "queued" ? "Waiting to train" : "Training")}</div>
          <div class="card-foot" style="display:block"><div class="progress is-indeterminate"><span></span></div></div></article>`);
      grid.innerHTML = cards.concat(jobs).join("") || `<div class="empty">No domains are loaded.</div>`;
    }

    grid.addEventListener("click", async (ev) => {
      const del = ev.target.closest("[data-delete]");
      const confirmBtn = ev.target.closest("[data-confirm]");
      const cancel = ev.target.closest("[data-cancel]");
      if (del) {
        const name = del.dataset.delete;
        const foot = del.closest("[data-foot]");
        foot.dataset.html = foot.innerHTML;
        foot.innerHTML = `<span class="meta" style="margin-right:auto">Delete ${esc(name)} and its adapter?</span>
          <button type="button" class="action" data-cancel><span>Cancel</span></button>
          <button type="button" class="btn sm" data-confirm="${esc(name)}">Delete</button>`;
      } else if (cancel) {
        const foot = cancel.closest("[data-foot]");
        foot.innerHTML = foot.dataset.html;
      } else if (confirmBtn) {
        const name = confirmBtn.dataset.confirm;
        confirmBtn.disabled = true;
        confirmBtn.textContent = "Deleting";
        try {
          await api("/domains/" + encodeURIComponent(name), { method: "DELETE" });
          if (highlight === name) highlight = null;
          await loadDomains();
          refreshHealth();
        } catch (e) {
          const card = confirmBtn.closest(".card");
          const foot = confirmBtn.closest("[data-foot]");
          foot.innerHTML = foot.dataset.html;
          card.insertAdjacentHTML("beforeend", `<div class="mt-16">${notice("error", "Could not delete", esc(e.message))}</div>`);
        }
      }
    });

    // ---- name validation
    function nameProblem(v) {
      if (!v) return "Enter a name for the domain.";
      if (!NAME_RE.test(v)) return "Use 2-32 characters: lowercase letters, digits and _, starting with a letter.";
      if (RESERVED.has(v)) return `"${v}" is a reserved name.`;
      if (domains.some((d) => d.name === v)) return `A domain called "${v}" already exists.`;
      return null;
    }
    function checkName(show) {
      const v = nameIn.value.trim().toLowerCase();
      const p = nameProblem(v);
      if (show) {
        nameIn.classList.toggle("is-invalid", !!p && !!v);
        nameHint.textContent = p && v ? p : "Lowercase letters, digits and _, starting with a letter. Example: astronomy";
        nameHint.classList.toggle("is-error", !!p && !!v);
      }
      return p;
    }
    nameIn.addEventListener("input", () => { checkName(true); updateSubmit(); });

    // ---- file selection
    function fileProblem(f) {
      if (!f) return "Choose a dataset file.";
      const ext = (f.name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
      if (![".jsonl", ".json", ".csv"].includes(ext)) return `Unsupported file type "${ext || "none"}". Use .jsonl, .json or .csv.`;
      if (f.size > MAX_UPLOAD_MB * 1024 * 1024) return `The file is ${fmtSize(f.size)}; the limit is ${MAX_UPLOAD_MB} MB.`;
      if (f.size === 0) return "The file is empty.";
      return null;
    }

    function setFile(f) {
      file = f || null;
      sampleQuery = null;
      const p = file ? fileProblem(file) : null;
      if (file) {
        drop.classList.add("has-file");
        drop.innerHTML = `<span class="icon-btn ${p ? "outline" : "is-on"}">${p ? ICON.close : ICON.check}</span>
          <span class="file-chip">${esc(file.name)} <span class="meta">${fmtSize(file.size)}</span></span>
          <span class="meta">${p ? esc(p) : "Drop another file or click to replace it."}</span>`;
        if (!p) readSample(file);
      } else {
        drop.classList.remove("has-file");
        drop.innerHTML = dropIdle;
      }
      updateSubmit();
    }

    function readSample(f) {
      // Remember one instruction from the file to suggest in the playground once the domain is ready.
      if (!/\.(jsonl|json)$/i.test(f.name)) return;
      f.slice(0, 64 * 1024).text().then((t) => {
        let rec = null;
        try {
          if (/\.jsonl$/i.test(f.name)) rec = JSON.parse(t.split(/\r?\n/).find((l) => l.trim()));
          else { const arr = JSON.parse(t); rec = Array.isArray(arr) ? arr[0] : null; }
        } catch (e) { rec = null; }
        if (rec) sampleQuery = rec.instruction || rec.question || rec.prompt || null;
      }).catch(() => {});
    }

    const dropIdle = drop.innerHTML;
    drop.addEventListener("click", () => fileIn.click());
    drop.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); fileIn.click(); } });
    fileIn.addEventListener("change", () => setFile(fileIn.files[0]));
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (ev) => { ev.preventDefault(); drop.classList.add("is-over"); }));
    ["dragleave", "dragend"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("is-over")));
    drop.addEventListener("drop", (ev) => {
      ev.preventDefault();
      drop.classList.remove("is-over");
      if (ev.dataTransfer.files && ev.dataTransfer.files[0]) setFile(ev.dataTransfer.files[0]);
    });

    function updateSubmit() {
      submit.disabled = !!tracking || !!checkName(false) || !!fileProblem(file);
    }

    function validationHtml(v) {
      if (!v) return "";
      const rows = `${fmtInt(v.n_rows)} rows read, ${fmtInt(v.n_kept)} kept` +
        (v.n_empty ? `, ${fmtInt(v.n_empty)} empty` : "") + (v.n_duplicates ? `, ${fmtInt(v.n_duplicates)} duplicate` : "");
      const items = (v.errors || []).map((e) => `<li>${esc(cap(e))}</li>`).concat((v.warnings || []).map((w) => `<li>${esc(cap(w))}</li>`));
      return `<p class="meta">${rows}.</p>${items.length ? `<ul class="ring-list mt-8">${items.join("")}</ul>` : ""}`;
    }

    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const name = nameIn.value.trim().toLowerCase();
      const np = checkName(true), fp = fileProblem(file);
      if (np || fp) {
        feedback.innerHTML = notice("error", "Check the form", esc(np || fp));
        return;
      }
      submit.disabled = true;
      submit.querySelector("span").textContent = "Uploading";
      feedback.innerHTML = "";
      const fd = new FormData();
      fd.append("name", name);
      fd.append("file", file, file.name);
      try {
        const r = await api("/domains", { method: "POST", body: fd });
        feedback.innerHTML = `<div class="notice fade-in"><div class="notice-title">Upload accepted</div>${validationHtml(r.validation)}</div>`;
        track(r.job_id, r.domain, sampleQuery);
        loadDomains();
        refreshHealth();
      } catch (e) {
        const v = e.body && e.body.detail && e.body.detail.validation;
        feedback.innerHTML = `<div class="notice is-error fade-in" role="alert"><div class="notice-title">${esc(v ? "The dataset did not pass validation" : "Upload failed")}</div>
          ${v ? validationHtml(v) : `<div class="muted">${esc(e.message)}</div>`}</div>`;
      } finally {
        submit.querySelector("span").textContent = "Upload and train";
        updateSubmit();
      }
    });

    // ---- job tracking
    function track(jobId, domain, sample) {
      tracking = { jobId, domain, sample: sample || null, fails: 0 };
      updateSubmit();
      progressBox.classList.remove("hide");
      progressBox.innerHTML = `<div class="stack-sm fade-in">
        <div class="divider-title"><span class="eyebrow">Training <span class="caps">&nbsp;${esc(domain)}</span></span><span class="meta num" data-pct></span></div>
        <div class="progress is-indeterminate" data-bar><span></span></div>
        <p class="body-sm" data-stage>Waiting to start</p>
        <p class="meta" data-detail></p></div>`;
      poll();
    }

    async function poll() {
      if (!tracking) return;
      const t = tracking;
      let job;
      try {
        job = await api("/jobs/" + encodeURIComponent(t.jobId));
        t.fails = 0;
      } catch (e) {
        t.fails += 1;
        $("[data-detail]", progressBox).textContent = e.status === 404
          ? "The server no longer knows this job (it may have restarted). Reload the page to see the current domains."
          : "Lost contact with the server, retrying.";
        if (e.status === 404) { tracking = null; updateSubmit(); return; }
        setTimeout(poll, 3000);
        return;
      }
      const bar = $("[data-bar]", progressBox);
      const stage = $("[data-stage]", progressBox);
      const detail = $("[data-detail]", progressBox);
      const pct = $("[data-pct]", progressBox);
      const p = job.progress || {};
      // wall-clock time since the job started; the worker's own elapsed_s only counts the training loop
      const elapsed = job.started_at ? Math.max(0, (Date.now() - Date.parse(job.started_at)) / 1000) : p.elapsed_s;
      if (job.state === "done") {
        bar.classList.remove("is-indeterminate");
        bar.classList.add("is-done");
        bar.firstElementChild.style.width = "100%";
        pct.textContent = "100%";
        $(".eyebrow", progressBox).innerHTML = `Trained <span class="caps">&nbsp;${esc(job.domain)}</span>`;
        const r = job.result || {};
        stage.textContent = `${cap(job.domain)} is ready and routable.`;
        const q = t.sample ? "?q=" + encodeURIComponent(t.sample) : "";
        detail.innerHTML = `Trained in ${esc(fmtDuration(r.wall_clock_s))}${r.steps ? `, ${esc(r.steps)} steps` : ""}${r.final_logged_loss != null ? `, final loss ${Number(r.final_logged_loss).toFixed(3)}` : ""}.
          <a class="action mt-16" style="display:inline-flex" href="/playground.html${q}"><span>Try it in the playground</span><span class="dot-ic">${ICON.arrow}</span></a>`;
        highlight = job.domain;
        tracking = null;
        form.reset();
        setFile(null);
        checkName(true);
        await loadDomains();
        refreshHealth();
        return;
      }
      if (job.state === "failed") {
        tracking = null;
        updateSubmit();
        progressBox.innerHTML = `<div class="notice is-error fade-in" role="alert"><div class="notice-title">Training ${esc(job.domain)} failed</div>
          <div class="muted">${esc(job.error || "Unknown error")}</div>
          ${job.log_tail ? `<pre class="code mt-16">${esc(job.log_tail.join("\n"))}</pre>` : ""}</div>`;
        loadDomains();
        refreshHealth();
        return;
      }
      if (job.percent != null && job.state === "training" && p.stage === "training") {
        bar.classList.remove("is-indeterminate");
        bar.firstElementChild.style.width = job.percent + "%";
        pct.textContent = Math.round(job.percent) + "%";
        stage.textContent = `Training: step ${p.step} of ${p.max_steps}${p.loss != null ? `, loss ${Number(p.loss).toFixed(3)}` : ""}`;
      } else {
        bar.classList.add("is-indeterminate");
        pct.textContent = "";
        stage.textContent = job.state === "queued" ? "Waiting for the training worker"
          : job.state === "registering" ? "Loading the new adapter into the running model"
          : "Loading the base model in the training process (about a minute)";
      }
      detail.textContent = (elapsed != null ? `${fmtDuration(elapsed)} elapsed. ` : "") +
        "Questions can still be asked while the domain trains; answers are slower meanwhile.";
      setTimeout(poll, 2000);
    }

    nameHint.textContent = "Lowercase letters, digits and _, starting with a letter. Example: astronomy";
    updateSubmit();
    loadDomains();
  }

  // ------------------------------------------------------------------------------ boot

  document.addEventListener("DOMContentLoaded", () => {
    renderChrome();
    refreshHealth();
    setInterval(refreshHealth, 20000);
    const page = document.body.dataset.page;
    if (page === "index") initHome();
    if (page === "playground") initPlayground();
    if (page === "domains") initDomains();
  });
})();
