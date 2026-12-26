const state = {
  threadId: `thread-${Math.random().toString(36).slice(2, 10)}`,
  sessionId: "default-session",
  selectedTraceId: null,
};

const qs = (id) => document.getElementById(id);

function initTabs() {
  const buttons = document.querySelectorAll(".nav-tab");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.tab);
    });
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${tabName}`);
  });
  if (tabName === "knowledge") refreshDocuments();
  if (tabName === "traces") refreshTraces();
}

async function refreshStatus() {
  try {
    const [healthRes, metricsRes] = await Promise.all([
      fetch("/health"),
      fetch(`/metrics/architecture?session_id=${encodeURIComponent(state.sessionId)}`),
    ]);
    const health = await healthRes.json();
    const metrics = await metricsRes.json();

    const pgChip = qs("status-postgres");
    pgChip.textContent = health.pgvector_ok ? "Postgres+pgvector: ok" : "Postgres: degraded";
    pgChip.className = `health-chip ${health.pgvector_ok ? "ok" : "bad"}`;

    const redisChip = qs("status-redis");
    redisChip.textContent = health.redis_ok ? "Redis: ok" : "Redis: degraded";
    redisChip.className = `health-chip ${health.redis_ok ? "ok" : "bad"}`;

    qs("status-budget").textContent =
      `Budget: $${metrics.session_spend_usd.toFixed(4)} / $${metrics.session_budget_usd.toFixed(2)}`;
    qs("rail-corpus-ver").textContent = `v${metrics.corpus_version} · ${metrics.chunks_count} chunks`;
  } catch {
    // Non-fatal UI refresh failure
  }
}

function updateArchitectureRail(layerEvents) {
  const mapIds = {
    "SERVICE EDGE": "badge-service-edge",
    CONTRACTS: "badge-contracts",
    "FAST STATE": "badge-fast-state",
    "AGENT CORE": "badge-agent-core",
    "DURABLE DATA": "badge-durable-data",
    "MODEL ACCESS": "badge-model-access",
    OBSERVABILITY: "badge-observability",
  };

  document.querySelectorAll(".layer-item").forEach((item) => {
    item.classList.remove("status-ok", "status-hit", "status-miss", "status-paused", "status-error");
  });

  const grouped = {};
  for (const ev of layerEvents || []) {
    grouped[ev.layer] = ev;
  }

  for (const [layer, ev] of Object.entries(grouped)) {
    const item = document.querySelector(`.layer-item[data-layer="${layer}"]`);
    if (item) {
      item.classList.add(`status-${ev.status}`);
      item.title = ev.detail || "";
    }
    const badgeId = mapIds[layer];
    if (badgeId && qs(badgeId)) {
      qs(badgeId).textContent = `${ev.status.toUpperCase()} · ${ev.latency_ms.toFixed(1)}ms`;
    }
  }
}

function clearEmptyChat() {
  const feed = qs("chat-messages");
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();
}

function appendUserMessage(text) {
  clearEmptyChat();
  const feed = qs("chat-messages");
  const card = document.createElement("div");
  card.className = "msg-card user";
  card.innerHTML = `<div class="msg-role"><span>CLIENT</span><span>${escapeHtml(state.threadId)}</span></div>
    <div class="msg-body">${escapeHtml(text)}</div>`;
  feed.appendChild(card);
  feed.scrollTop = feed.scrollHeight;
}

function appendAssistantResponse(data) {
  clearEmptyChat();
  const feed = qs("chat-messages");
  const card = document.createElement("div");
  card.className = "msg-card assistant";

  const citationsHtml =
    data.citations && data.citations.length
      ? `<div class="citations-box">
          <div class="mono-meta">Retrieved Citations (Postgres + pgvector)</div>
          ${data.citations
            .map(
              (c, i) => `
              <div class="citation-pill">
                <div class="citation-head">
                  <span>[${i + 1}] ${escapeHtml(c.document_title)} (${escapeHtml(c.source)})</span>
                  <span>score=${Number(c.score).toFixed(3)}</span>
                </div>
                <div>${escapeHtml(c.excerpt)}</div>
              </div>`
            )
            .join("")}
        </div>`
      : "";

  const toolsHtml =
    data.tool_calls && data.tool_calls.length
      ? `<div class="tools-box">
          <div class="mono-meta">LangGraph Tool Executions</div>
          ${data.tool_calls
            .map(
              (t) => `
              <div class="citation-pill">
                <div class="citation-head">
                  <span>${escapeHtml(t.tool_name)}</span>
                  <span>${t.duration_ms}ms</span>
                </div>
                <div>${escapeHtml(t.result)}</div>
              </div>`
            )
            .join("")}
        </div>`
      : "";

  const traceLinkHtml = data.trace_id
    ? `<button type="button" class="trace-link-btn" data-trace-id="${escapeHtml(data.trace_id)}">
        trace:${escapeHtml(data.trace_id)}
      </button>`
    : "";

  card.innerHTML = `
    <div class="msg-role">
      <span>ASSISTANT · ${escapeHtml(data.status.toUpperCase())} · route=${escapeHtml(data.route_taken)}</span>
      <span>${data.cache_hit ? "REDIS CACHE HIT" : "LIVE GRAPH RUN"}</span>
    </div>
    <div class="msg-body">${escapeHtml(data.answer)}</div>
    ${toolsHtml}
    ${citationsHtml}
    <div class="msg-metrics">
      <span>provider=${escapeHtml(data.provider_used)}</span>
      <span>model=${escapeHtml(data.model_used)}</span>
      <span>tokens=${data.usage.total_tokens}</span>
      <span>cost=$${Number(data.usage.cost_usd).toFixed(6)}</span>
      <span>latency=${data.latency_ms}ms</span>
      ${traceLinkHtml}
    </div>`;

  const traceBtn = card.querySelector(".trace-link-btn");
  if (traceBtn) {
    traceBtn.addEventListener("click", async () => {
      state.selectedTraceId = data.trace_id;
      switchTab("traces");
      await loadTraceDetail(data.trace_id);
    });
  }

  feed.appendChild(card);
  feed.scrollTop = feed.scrollHeight;
}

function toggleReviewBanner(show, data) {
  const banner = qs("review-banner");
  if (!show) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  qs("review-checkpoint-id").textContent = data.checkpoint_id
    ? `checkpoint:${data.checkpoint_id.slice(0, 14)}`
    : "checkpoint:active";
  qs("review-edited-answer").value = data.answer || "";
}

async function parseJsonSafely(res) {
  const raw = await res.text();
  try {
    return JSON.parse(raw);
  } catch {
    return { detail: raw || `HTTP ${res.status}` };
  }
}

async function sendChat(message) {
  const sendBtn = qs("btn-send-chat");
  sendBtn.disabled = true;
  appendUserMessage(message);

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        thread_id: state.threadId,
        session_id: state.sessionId,
        model_tier: qs("select-model-tier").value,
        provider_preference: qs("select-provider").value,
        use_cache: qs("chk-use-cache").checked,
        require_human_review: qs("chk-human-review").checked,
        top_k: 4,
      }),
    });
    const data = await parseJsonSafely(res);
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    updateArchitectureRail(data.layer_events);
    appendAssistantResponse(data);
    toggleReviewBanner(data.status === "awaiting_review", data);
    await refreshStatus();
  } catch (err) {
    appendAssistantResponse({
      status: "error",
      route_taken: "edge",
      cache_hit: false,
      answer: `Request failed: ${err.message}`,
      citations: [],
      tool_calls: [],
      provider_used: "none",
      model_used: "none",
      usage: { total_tokens: 0, cost_usd: 0 },
      latency_ms: 0,
      trace_id: "",
    });
  } finally {
    sendBtn.disabled = false;
  }
}

async function submitReview(approved) {
  const edited = qs("review-edited-answer").value.trim();
  const note = qs("review-note-input").value.trim();
  const res = await fetch("/chat/resume", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      thread_id: state.threadId,
      session_id: state.sessionId,
      approved,
      reviewer_note: note,
      edited_answer: approved && edited ? edited : null,
    }),
  });
  const data = await parseJsonSafely(res);
  if (res.ok) {
    toggleReviewBanner(false);
    updateArchitectureRail(data.layer_events);
    appendAssistantResponse(data);
    await refreshStatus();
  }
}

async function refreshDocuments() {
  const wrap = qs("documents-table-wrap");
  const res = await fetch("/documents");
  const docs = await parseJsonSafely(res);
  if (!res.ok) {
    wrap.innerHTML = `<p class="muted">Failed to load documents: ${escapeHtml(docs.detail || res.status)}</p>`;
    return;
  }
  if (!docs.length) {
    wrap.innerHTML = `<p class="muted">No documents indexed yet.</p>`;
    return;
  }
  wrap.innerHTML = `<table>
    <thead><tr><th>Title</th><th>Source</th><th>Chunks</th><th>Created</th></tr></thead>
    <tbody>
      ${docs
        .map(
          (d) => `<tr>
            <td>${escapeHtml(d.title)}</td>
            <td><code>${escapeHtml(d.source)}</code></td>
            <td>${d.chunk_count}</td>
            <td>${new Date(d.created_at).toLocaleString()}</td>
          </tr>`
        )
        .join("")}
    </tbody>
  </table>`;
}

async function refreshTraces() {
  const list = qs("traces-list");
  const res = await fetch("/traces?limit=25");
  const traces = await parseJsonSafely(res);
  if (!res.ok) {
    list.innerHTML = `<p class="muted">Failed to load traces: ${escapeHtml(traces.detail || res.status)}</p>`;
    return;
  }
  if (!traces.length) {
    list.innerHTML = `<p class="muted">No out-of-band traces recorded yet. Send a chat request first.</p>`;
    return;
  }
  list.innerHTML = traces
    .map(
      (t) => `
      <button type="button" class="trace-row ${state.selectedTraceId === t.trace_id ? "selected" : ""}" data-id="${escapeHtml(t.trace_id)}">
        <div class="trace-row-top">
          <span>${escapeHtml(t.status.toUpperCase())} · ${t.cache_hit ? "HIT" : escapeHtml(t.provider_used)}</span>
          <span>${t.latency_ms}ms · ${t.total_tokens} tok</span>
        </div>
        <div class="trace-row-query">${escapeHtml(t.query)}</div>
      </button>`
    )
    .join("");

  list.querySelectorAll(".trace-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedTraceId = btn.dataset.id;
      refreshTraces();
      loadTraceDetail(btn.dataset.id);
    });
  });

  if (!state.selectedTraceId && traces[0]) {
    state.selectedTraceId = traces[0].trace_id;
    loadTraceDetail(traces[0].trace_id);
  }
}

async function loadTraceDetail(traceId) {
  const container = qs("trace-detail-view");
  const res = await fetch(`/traces/${encodeURIComponent(traceId)}`);
  const detail = await parseJsonSafely(res);
  if (!res.ok) {
    container.textContent = detail.detail || "Trace not found.";
    return;
  }
  const t = detail.trace;
  const maxMs = Math.max(1, ...detail.spans.map((s) => s.duration_ms));
  container.innerHTML = `
    <div class="eval-summary">
      <span>trace_id=${escapeHtml(t.trace_id)}</span>
      <span>status=${escapeHtml(t.status)}</span>
      <span>model=${escapeHtml(t.model_used)}</span>
      <span>cost=$${Number(t.cost_usd).toFixed(6)}</span>
      <span>total=${t.latency_ms}ms</span>
    </div>
    <div class="results-list">
      ${detail.spans
        .map((sp) => {
          const width = Math.max(4, Math.round((sp.duration_ms / maxMs) * 100));
          return `<div class="span-bar-row">
            <div class="span-bar-head">
              <span><strong>${escapeHtml(sp.layer)}</strong> · ${escapeHtml(sp.name)}</span>
              <span>${sp.duration_ms}ms (${escapeHtml(sp.status)})</span>
            </div>
            <div class="span-track"><div class="span-fill" style="width:${width}%"></div></div>
            <div class="mono-meta">${escapeHtml(JSON.stringify(sp.attributes))}</div>
          </div>`;
        })
        .join("")}
    </div>`;
}

async function runEvals() {
  const btn = qs("btn-run-evals");
  btn.disabled = true;
  btn.textContent = "Running...";
  try {
    const res = await fetch("/evals/run", { method: "POST" });
    const report = await parseJsonSafely(res);
    if (!res.ok) {
      qs("eval-results-wrap").innerHTML =
        `<p class="muted">Eval gate error: ${escapeHtml(report.detail || res.status)}</p>`;
      return;
    }
    const summary = qs("eval-summary-bar");
    summary.classList.remove("hidden");
    summary.innerHTML = `
      <span>Passed: ${report.passed_cases}/${report.total_cases} (${(report.pass_rate * 100).toFixed(0)}%)</span>
      <span>Avg Keyword Recall: ${report.avg_keyword_recall.toFixed(2)}</span>
      <span>Avg Latency: ${report.avg_latency_ms}ms</span>`;

    qs("eval-results-wrap").innerHTML = report.results
      .map(
        (r) => `
        <div class="citation-pill">
          <div class="citation-head">
            <span>${r.passed ? "PASS" : "FAIL"} · ${escapeHtml(r.case_id)}</span>
            <span>recall=${r.keyword_recall.toFixed(2)} · grounded=${r.citation_grounded} · ${r.latency_ms}ms</span>
          </div>
          <div><strong>Q:</strong> ${escapeHtml(r.question)}</div>
          <div class="muted">${escapeHtml(r.answer_preview)}</div>
        </div>`
      )
      .join("");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Eval Suite";
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  qs("active-thread-label").textContent = state.threadId;
  qs("active-session-label").textContent = state.sessionId;
  refreshStatus();

  qs("btn-new-thread").addEventListener("click", () => {
    state.threadId = `thread-${Math.random().toString(36).slice(2, 10)}`;
    qs("active-thread-label").textContent = state.threadId;
    toggleReviewBanner(false);
    qs("chat-messages").innerHTML = `<div class="empty-state"><h3>New thread started</h3><p>Thread <code>${escapeHtml(state.threadId)}</code> ready for stateful LangGraph checkpoints.</p></div>`;
  });

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      qs("chat-input").value = chip.dataset.prompt;
      qs("chat-input").focus();
    });
  });

  qs("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = qs("chat-input");
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    await sendChat(text);
  });

  qs("btn-review-approve").addEventListener("click", () => submitReview(true));
  qs("btn-review-reject").addEventListener("click", () => submitReview(false));

  qs("ingest-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await fetch("/documents/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: qs("ingest-title").value.trim(),
        source: qs("ingest-source").value.trim(),
        content: qs("ingest-content").value.trim(),
      }),
    });
    const data = await parseJsonSafely(res);
    if (res.ok) {
      qs("ingest-feedback").textContent =
        `Indexed ${data.chunks_indexed} chunks (${data.embedding_dim}-d) -> corpus v${data.corpus_version}`;
      qs("ingest-title").value = "";
      qs("ingest-content").value = "";
      await Promise.all([refreshDocuments(), refreshStatus()]);
    } else {
      qs("ingest-feedback").textContent = `Error: ${data.detail || "Ingest failed"}`;
    }
  });

  qs("search-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = qs("search-query").value.trim();
    if (!query) return;
    const res = await fetch("/documents/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 4, min_score: 0.0 }),
    });
    const hits = await parseJsonSafely(res);
    if (!res.ok) {
      qs("search-results").innerHTML = `<p class="muted">Search failed: ${escapeHtml(hits.detail || res.status)}</p>`;
      return;
    }
    qs("search-results").innerHTML = hits.length
      ? hits
          .map(
            (h) => `<div class="citation-pill">
              <div class="citation-head">
                <span>${escapeHtml(h.document_title)} (#${h.chunk_index})</span>
                <span>score=${Number(h.score).toFixed(4)}</span>
              </div>
              <div>${escapeHtml(h.content)}</div>
            </div>`
          )
          .join("")
      : `<p class="muted">No matching chunks found.</p>`;
  });

  qs("btn-refresh-docs").addEventListener("click", refreshDocuments);
  qs("btn-refresh-traces").addEventListener("click", refreshTraces);
  qs("btn-run-evals").addEventListener("click", runEvals);
});
