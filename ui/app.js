(() => {
  "use strict";

  const PARK_REASON_ZH = {
    slice_highlight: "诊断切片亮眼",
    underpowered_sample: "样本/Seed 不足",
    positive_mean_trend: "均值正向潜力",
    other: "其他候选保留",
  };

  const ACTION_ZH = {
    guide: "方向指导",
    prioritize: "设为优先探索",
    prune: "人工停探剪枝",
    request_stage_b: "请求关注 Stage-B",
    promote_reserve: "候选池提拔探索",
    resolve_reframe: "解除 REFRAME 暂停",
    clear_block: "解除 BLOCKED 状态",
  };

  const STATUS_META = {
    keep: { label: "保留 (keep)", color: "var(--good)", cls: "pill-good" },
    milestone: { label: "里程碑", color: "var(--good)", cls: "pill-good" },
    completed: { label: "已完成", color: "var(--good)", cls: "pill-good" },
    pending: { label: "待执行", color: "var(--accent)", cls: "pill-accent" },
    revisiting: { label: "回炉重探中", color: "var(--cyan)", cls: "pill-parked" },
    revisited_expanded: { label: "已回炉展开", color: "var(--cyan)", cls: "pill-parked" },
    parked: { label: "候选池中", color: "var(--warn)", cls: "pill-warn" },
    evicted_from_reserve: { label: "已淘汰出池", color: "var(--muted-node)", cls: "pill-muted" },
    pruned: { label: "已剪枝", color: "var(--muted-node)", cls: "pill-muted" },
    pivoted: { label: "已转向", color: "var(--muted-node)", cls: "pill-muted" },
    discard: { label: "已弃用", color: "var(--muted-node)", cls: "pill-muted" },
    crash: { label: "运行异常", color: "var(--bad)", cls: "pill-bad" },
    reframe_alert: { label: "REFRAME 警报", color: "var(--warn)", cls: "pill-warn" },
  };

  const VERDICT_ZH = {
    DEEPEN: "深化 (DEEPEN)",
    EXTEND: "续跑 (EXTEND)",
    DIAGNOSE: "诊断 (DIAGNOSE)",
    PARK: "入候选池 (PARK)",
    PIVOT: "转向 (PIVOT)",
    KILL: "剪枝 (KILL)",
    REFRAME: "重大转向 (REFRAME)",
  };

  const PHASE_ZH = {
    IDLE: "空闲 (IDLE)",
    WAITING: "等待实验 (WAITING)",
    BUILDING: "方案构建派发中 (BUILDING)",
    REPAIRING: "工程自愈中 (REPAIRING)",
    PAUSED_KILLED: "已手动中止 (PAUSED)",
    REFRAME_ALERT: "重要发现待定 (REFRAME)",
  };

  const SCORE_DIM_ZH = {
    novelty: "新颖性 (Novelty)",
    rigor: "严谨度 (Rigor)",
    mechanism_clarity: "机理清晰度",
    empirical_strength: "实证强度",
    significance: "重要程度",
    calibration: "概率校准",
    efficiency: "计算效率",
    transfer: "迁移鲁棒性",
  };

  const state = {
    projects: [],
    currentProject: "",
    data: null,
    selectedNodeId: null,
    nodeDetailCache: {},
    compareIds: [],
    layoutDir: "LR",
    filterMode: "all",
    searchQuery: "",
    reserveTab: "parked",
    dockMode: "default",
    activeTab: "overview",
    promoteTargetId: null,
    langMode: localStorage.getItem("ccf_ar_lang") || "zh",
    translating: false,
    token: localStorage.getItem("ccf_ar_token") || "",
    autoRefreshTimer: null,
    transform: { x: 40, y: 40, scale: 1 },
    nodePositions: {},
    isPanning: false,
    panStart: null,
    dragMoved: false,
  };

  function tr(raw) {
    if (raw === null || raw === undefined) return "";
    const s = String(raw);
    if (state.langMode === "zh" && state.data && state.data.zh_by_text && state.data.zh_by_text[s]) {
      return state.data.zh_by_text[s];
    }
    return s;
  }

  function zhVerdict(v) {
    if (!v) return "-";
    const up = String(v).toUpperCase();
    return VERDICT_ZH[up] || v;
  }

  function zhPhase(p) {
    if (!p) return "-";
    return PHASE_ZH[p] || p;
  }

  const $ = (id) => document.getElementById(id);

  function escapeHtml(raw) {
    return String(raw == null ? "" : raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(v, digits = 4) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
    const n = Number(v);
    if (Math.abs(n) >= 100) return n.toFixed(2);
    return n.toFixed(digits).replace(/0+$/, "").replace(/\.$/, "") || "0";
  }

  function fmtDelta(d) {
    if (d === null || d === undefined || Number.isNaN(Number(d))) return "-";
    const n = Number(d);
    const sign = n > 0 ? "+" : "";
    return sign + fmtNum(n, 4);
  }

  function toast(msg, kind = "ok") {
    const el = document.createElement("div");
    el.className = "toast " + kind;
    el.textContent = msg;
    $("toastStack").appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3600);
  }

  async function apiFetch(url, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    if (state.token) headers["X-CCF-Token"] = state.token;
    if (options.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const resp = await fetch(url, Object.assign({}, options, { headers }));
    const payload = await resp.json().catch(() => ({ ok: false, error: "Invalid server JSON" }));
    if (resp.status === 401) {
      $("tokenModal").classList.remove("hidden");
      throw new Error(payload.error || "需要访问口令");
    }
    if (!resp.ok || payload.ok === false) {
      throw new Error(payload.error || "请求失败 (" + resp.status + ")");
    }
    return payload;
  }

  function renderSimpleMarkdown(raw) {
    const escaped = escapeHtml(raw || "");
    const lines = escaped.split(/\r?\n/);
    const out = [];
    let inList = false;
    let inPre = false;
    for (const line of lines) {
      if (line.trim().startsWith("```")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(inPre ? "</pre>" : "<pre>");
        inPre = !inPre;
        continue;
      }
      if (inPre) {
        out.push(line);
        continue;
      }
      if (line.startsWith("### ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h4>" + inlineFormat(line.slice(4)) + "</h4>");
      } else if (line.startsWith("## ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h3>" + inlineFormat(line.slice(3)) + "</h3>");
      } else if (line.startsWith("# ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h2>" + inlineFormat(line.slice(2)) + "</h2>");
      } else if (/^\s*[-*]\s+/.test(line)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push("<li>" + inlineFormat(line.replace(/^\s*[-*]\s+/, "")) + "</li>");
      } else if (line.trim() === "") {
        if (inList) { out.push("</ul>"); inList = false; }
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<p>" + inlineFormat(line) + "</p>");
      }
    }
    if (inList) out.push("</ul>");
    if (inPre) out.push("</pre>");
    return out.join("\n");
  }

  function inlineFormat(s) {
    return s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  }

  /* ---------------- Data Loading ---------------- */
  async function loadProjects(refresh = false) {
    const res = await apiFetch("/api/projects" + (refresh ? "?refresh=1" : ""));
    state.projects = res.projects || [];
    const mode = res.mode || {};
    $("modeBadge").textContent = (mode.storage || "nas") + (mode.server ? " · " + mode.server : "");

    const sel = $("projectSelect");
    const prev = state.currentProject;
    sel.innerHTML = "";
    if (!state.projects.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "未发现已初始化项目";
      sel.appendChild(opt);
      return;
    }
    for (const p of state.projects) {
      const opt = document.createElement("option");
      opt.value = p.project_dir;
      opt.textContent = `${p.name} (W${p.wave} · ${p.node_count}节点 · 池${p.parked_count})`;
      sel.appendChild(opt);
    }
    const urlProj = new URLSearchParams(window.location.search).get("project");
    if (urlProj && state.projects.some((p) => p.project_dir === urlProj)) {
      state.currentProject = urlProj;
    } else if (prev && state.projects.some((p) => p.project_dir === prev)) {
      state.currentProject = prev;
    } else {
      state.currentProject = state.projects[0].project_dir;
    }
    sel.value = state.currentProject;
    await loadProjectState(state.currentProject, { fitIfFirst: !prev });
  }

  async function loadProjectState(projectDir, opts = {}) {
    if (!projectDir) return;
    const res = await apiFetch("/api/project?project=" + encodeURIComponent(projectDir));
    state.data = res.data;
    state.nodeDetailCache = {};

    const nodes = (state.data && state.data.nodes) || {};
    if (!state.selectedNodeId || !nodes[state.selectedNodeId]) {
      state.selectedNodeId = state.data.champion_node_id || Object.keys(nodes)[0] || null;
    }
    state.compareIds = state.compareIds.filter((id) => Boolean(nodes[id]));
    if (!state.compareIds.length && state.selectedNodeId) {
      const baselineId = Object.keys(nodes).find((k) => nodes[k].is_baseline);
      if (baselineId) state.compareIds.push(baselineId);
      if (state.selectedNodeId && state.selectedNodeId !== baselineId) {
        state.compareIds.push(state.selectedNodeId);
      }
    }

    renderAll();
    if (opts.fitIfFirst) {
      fitTreeToCanvas();
    }
    if (state.selectedNodeId) {
      fetchNodeDetail(state.selectedNodeId);
    }
  }

  async function fetchNodeDetail(nodeId) {
    if (!state.currentProject || !nodeId) return;
    if (state.nodeDetailCache[nodeId]) {
      renderOverviewDetailTab();
      renderCriticTab();
      return;
    }
    try {
      const res = await apiFetch(
        `/api/node?project=${encodeURIComponent(state.currentProject)}&node_id=${encodeURIComponent(nodeId)}`
      );
      state.nodeDetailCache[nodeId] = res.data;
      if (state.selectedNodeId === nodeId) {
        renderOverviewDetailTab();
        renderCriticTab();
      }
    } catch (err) {
      // Keep base view working even if detail fetch fails
    }
  }

  /* ---------------- Rendering Orchestration ---------------- */
  function renderAll() {
    renderTopBar();
    renderAlertBanner();
    renderTreeCanvas();
    renderInspector();
    renderReserveDock();
  }

  function renderTopBar() {
    const d = state.data;
    if (!d) return;
    const rt = d.runtime || {};
    const nodes = d.nodes || {};
    $("kpiWave").textContent = "W" + String(rt.wave || 0).padStart(3, "0");
    $("kpiPhase").textContent = zhPhase(rt.phase || "IDLE");

    const champId = d.champion_node_id;
    const champ = champId ? nodes[champId] : null;
    if (champ && champ.primary_value !== null && champ.primary_value !== undefined) {
      $("kpiChamp").textContent = `${fmtNum(champ.primary_value)} (${champId})`;
    } else {
      $("kpiChamp").textContent = "-";
    }

    $("kpiFrontier").textContent = String((d.active_frontier || []).length);
    const pendingHitl = (d.human_directives || []).filter(
      (x) => (x.status || "active") === "active" && (x.consumed_wave === null || x.consumed_wave === undefined)
    ).length;
    $("kpiHitl").textContent = String(pendingHitl);
    $("hitlTabCount").textContent = String(pendingHitl);

    const lockEl = $("kpiLock");
    const locks = d.eval_locks || {};
    if (locks.ok) {
      lockEl.textContent = "已锁定";
      lockEl.style.color = "var(--good)";
    } else {
      lockEl.textContent = "异常!";
      lockEl.style.color = "var(--bad)";
    }
    $("compareCount").textContent = String(state.compareIds.length);
    $("compareTabCount").textContent = String(state.compareIds.length);

    const untran = Number(d.untranslated_count || 0);
    const trBtn = $("btnTranslateZh");
    if (state.translating) {
      trBtn.disabled = true;
      trBtn.textContent = "⏳ 翻译中 (low)…";
    } else if (untran > 0) {
      trBtn.disabled = false;
      trBtn.innerHTML = `🌐 翻译中文 (<span id="untranslatedCount">${untran}</span>)`;
      trBtn.classList.add("btn-warn");
      trBtn.classList.remove("btn-ghost");
    } else {
      trBtn.disabled = true;
      trBtn.innerHTML = `✓ 已全中文化 (<span id="untranslatedCount">0</span>)`;
      trBtn.classList.remove("btn-warn");
      trBtn.classList.add("btn-ghost");
    }
    $("btnLangMode").textContent = state.langMode === "zh" ? "显示：中文" : "显示：原文";
  }

  function renderAlertBanner() {
    const d = state.data;
    const banner = $("alertBanner");
    if (!d) { banner.classList.add("hidden"); return; }
    const rt = d.runtime || {};
    const phase = String(rt.phase || "");
    if (phase === "REFRAME_ALERT") {
      banner.classList.remove("hidden", "is-blocked");
      $("alertBadge").textContent = "REFRAME 发现暂停";
      $("alertMessage").textContent = `节点 ${rt.reframe_node_id || "?"}: ${rt.reframe_rationale || "触发重大发现转向提醒，请确认是否继续或调整任务书。"}`;
      $("btnResolveAlert").textContent = "放行 REFRAME 并写入指令";
      $("btnResolveAlert").dataset.action = "resolve_reframe";
    } else if (phase.startsWith("BLOCKED")) {
      banner.classList.remove("hidden");
      banner.classList.add("is-blocked");
      $("alertBadge").textContent = phase;
      $("alertMessage").textContent = rt.block_reason || "守护进程处于阻塞状态，核查后可解除继续。";
      $("btnResolveAlert").textContent = "核查无误，解除阻塞";
      $("btnResolveAlert").dataset.action = "clear_block";
    } else {
      banner.classList.add("hidden");
    }
  }

  /* ---------------- Tree Layout & SVG Rendering ---------------- */
  function computeTreeLayout(nodes, dir) {
    const ids = Object.keys(nodes);
    if (!ids.length) return { positions: {}, width: 400, height: 300 };

    const children = {};
    for (const id of ids) children[id] = [];
    const roots = [];
    for (const id of ids) {
      const pid = nodes[id].parent_id;
      if (pid && nodes[pid] && pid !== id) {
        children[pid].push(id);
      } else {
        roots.push(id);
      }
    }
    const sortByCreated = (a, b) => {
      const na = nodes[a], nb = nodes[b];
      if (Boolean(na.is_baseline) !== Boolean(nb.is_baseline)) return na.is_baseline ? -1 : 1;
      return String(na.created_at || "").localeCompare(String(nb.created_at || "")) || a.localeCompare(b);
    };
    roots.sort(sortByCreated);
    for (const id of ids) children[id].sort(sortByCreated);

    const cardW = 236;
    const cardH = 94;
    const gapAlong = dir === "LR" ? 72 : 58;
    const gapCross = dir === "LR" ? 26 : 30;
    const spanUnit = dir === "LR" ? (cardH + gapCross) : (cardW + gapCross);
    const depthStep = dir === "LR" ? (cardW + gapAlong) : (cardH + gapAlong);

    const visited = new Set();
    const positions = {};
    let nextLeafIdx = 0;

    function place(nid, depth) {
      if (visited.has(nid)) return null;
      visited.add(nid);
      const kids = (children[nid] || []).filter((k) => !visited.has(k));
      let crossPos;
      if (!kids.length) {
        crossPos = nextLeafIdx * spanUnit;
        nextLeafIdx += 1;
      } else {
        const kidCoords = [];
        for (const k of kids) {
          const c = place(k, depth + 1);
          if (c !== null) kidCoords.push(c);
        }
        crossPos = kidCoords.length
          ? (kidCoords[0] + kidCoords[kidCoords.length - 1]) / 2
          : (nextLeafIdx++ * spanUnit);
      }
      positions[nid] = dir === "LR"
        ? { x: depth * depthStep, y: crossPos, w: cardW, h: cardH }
        : { x: crossPos, y: depth * depthStep, w: cardW, h: cardH };
      return crossPos;
    }

    for (const r of roots) {
      place(r, 0);
      nextLeafIdx += 0.35;
    }
    for (const id of ids) {
      if (!visited.has(id)) {
        place(id, 0);
      }
    }
    let maxX = 0, maxY = 0;
    for (const p of Object.values(positions)) {
      maxX = Math.max(maxX, p.x + p.w);
      maxY = Math.max(maxY, p.y + p.h);
    }
    return { positions, width: maxX + 80, height: maxY + 80 };
  }

  function matchesFilter(node) {
    const mode = state.filterMode;
    const st = String(node.status || "");
    if (mode === "frontier" && !node.is_active_frontier && !node.is_baseline) return false;
    if (mode === "stage_b" && node.stage !== "B") return false;
    if (mode === "keep" && !["keep", "milestone", "revisiting"].includes(st) && !node.is_champion && !node.is_baseline) return false;
    if (mode === "hide_pruned" && ["pruned", "pivoted", "discard", "evicted_from_reserve"].includes(st)) return false;

    const q = state.searchQuery.trim().toLowerCase();
    if (q) {
      const hay = `${node.node_id} ${node.title || ""} ${tr(node.title || "")} ${node.hypothesis || ""} ${tr(node.hypothesis || "")} ${node.critic_verdict || ""} ${zhVerdict(node.critic_verdict)}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }

  function renderTreeCanvas() {
    const d = state.data;
    const nodes = (d && d.nodes) || {};
    const ids = Object.keys(nodes);
    const edgesEl = $("edgesLayer");
    const nodesEl = $("nodesLayer");
    edgesEl.innerHTML = "";
    nodesEl.innerHTML = "";

    if (!ids.length) {
      $("canvasEmpty").classList.remove("hidden");
      return;
    }
    $("canvasEmpty").classList.add("hidden");

    const layout = computeTreeLayout(nodes, state.layoutDir);
    state.nodePositions = layout.positions;

    // 1. Render parent->child & Stage-B support edges
    for (const id of ids) {
      const n = nodes[id];
      const childPos = layout.positions[id];
      if (!childPos) continue;
      const pid = n.parent_id;
      const vis = matchesFilter(n);

      if (pid && layout.positions[pid]) {
        const pPos = layout.positions[pid];
        const isRevisit = n.status === "revisiting" || Number(n.revisit_count || 0) > 0 || Boolean(n.human_override);
        const path = makeEdgePath(pPos, childPos, state.layoutDir);
        const el = document.createElementNS("http://www.w3.org/2000/svg", "path");
        el.setAttribute("d", path);
        let cls = isRevisit ? "edge-revisit" : "edge-path";
        if (id === state.selectedNodeId || pid === state.selectedNodeId) cls += " edge-highlight";
        el.setAttribute("class", cls);
        el.setAttribute("marker-end", isRevisit ? "url(#arrowRevisit)" : "url(#arrowDefault)");
        if (!vis && !matchesFilter(nodes[pid])) el.style.opacity = "0.22";
        edgesEl.appendChild(el);
      }

      const sup = n.supporting_stage_a_node;
      if (sup && sup !== pid && layout.positions[sup]) {
        const sPos = layout.positions[sup];
        const el = document.createElementNS("http://www.w3.org/2000/svg", "path");
        el.setAttribute("d", makeEdgePath(sPos, childPos, state.layoutDir, 28));
        el.setAttribute("class", "edge-stageb");
        el.setAttribute("marker-end", "url(#arrowStageB)");
        edgesEl.appendChild(el);
      }
    }

    // 2. Render node cards
    for (const id of ids) {
      const n = nodes[id];
      const pos = layout.positions[id];
      if (!pos) continue;
      const stMeta = STATUS_META[n.status] || { label: n.status || "-", color: "var(--muted-node)" };
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      let gCls = "tree-node";
      if (id === state.selectedNodeId) gCls += " selected";
      if (n.is_champion) gCls += " champion";
      if (!matchesFilter(n)) gCls += " dimmed";
      g.setAttribute("class", gCls);
      g.setAttribute("transform", `translate(${pos.x},${pos.y})`);

      const inCmp = state.compareIds.includes(id);
      const tags = [];
      if (n.is_baseline) tags.push("BASE");
      tags.push("S" + (n.stage || "A"));
      tags.push("T" + (n.tier || 1));
      if (n.is_champion) tags.push("🏆");
      if (n.human_priority || n.active_directive_count > 0) tags.push("📌");
      if (n.unconverged_or_grokking_flag) tags.push("⚡");
      if (n.serendipity_flag) tags.push("🌟");

      const valText = n.primary_value !== null && n.primary_value !== undefined ? fmtNum(n.primary_value) : "待定";
      const dVal = n.delta_vs_baseline;
      const dText = n.is_baseline ? "基准线" : (dVal !== null && dVal !== undefined ? fmtDelta(dVal) : "");
      const dCls = dVal > 0 ? "node-delta-pos" : (dVal < 0 ? "node-delta-neg" : "node-delta-neu");
      const rawTitle = tr(n.title || id);
      const titleClean = rawTitle.length > 16 && /[\u4e00-\u9fff]/.test(rawTitle)
        ? rawTitle.slice(0, 15) + "…"
        : (rawTitle.length > 22 ? rawTitle.slice(0, 21) + "…" : rawTitle);
      const idClean = id.length > 18 ? id.slice(0, 17) + "…" : id;
      const verdictTxt = n.critic_verdict ? zhVerdict(n.critic_verdict) : stMeta.label;

      g.innerHTML = `
        <rect class="node-card-bg" x="0" y="0" width="${pos.w}" height="${pos.h}" rx="10" ry="10"></rect>
        <rect class="node-accent-bar" x="0" y="6" width="5" height="${pos.h - 12}" fill="${stMeta.color}"></rect>
        <text class="node-id-txt" x="14" y="20">${escapeHtml(idClean)}</text>
        <text class="node-meta-txt" x="${pos.w - 58}" y="20" text-anchor="end">${escapeHtml(tags.join(" · "))}</text>
        <g class="node-cmp-btn" data-cmp-id="${escapeHtml(id)}">
          <rect class="node-cmp-bg ${inCmp ? "active" : ""}" x="${pos.w - 52}" y="7" width="44" height="18" rx="5"></rect>
          <text class="node-cmp-txt ${inCmp ? "active" : ""}" x="${pos.w - 30}" y="19" text-anchor="middle">${inCmp ? "✓对比" : "+对比"}</text>
        </g>
        <text class="node-title-txt" x="14" y="42">${escapeHtml(titleClean)}</text>
        <text class="node-metric-txt" x="14" y="66">${escapeHtml(valText)}</text>
        <text class="${dCls}" x="88" y="66">${escapeHtml(dText)}</text>
        <text class="node-meta-txt" x="14" y="83">${escapeHtml(verdictTxt)}</text>
      `;

      g.addEventListener("click", (ev) => {
        if (state.dragMoved) return;
        const cmpTarget = ev.target.closest(".node-cmp-btn");
        if (cmpTarget) {
          ev.stopPropagation();
          toggleCompare(id);
          return;
        }
        selectNode(id);
      });
      nodesEl.appendChild(g);
    }

    applyViewportTransform();
  }

  function makeEdgePath(fromPos, toPos, dir, curveOffset = 0) {
    if (dir === "LR") {
      const x1 = fromPos.x + fromPos.w;
      const y1 = fromPos.y + fromPos.h / 2 + curveOffset * 0.2;
      const x2 = toPos.x;
      const y2 = toPos.y + toPos.h / 2 - curveOffset * 0.2;
      const mx = (x1 + x2) / 2;
      return `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
    }
    const x1 = fromPos.x + fromPos.w / 2 + curveOffset * 0.2;
    const y1 = fromPos.y + fromPos.h;
    const x2 = toPos.x + toPos.w / 2 - curveOffset * 0.2;
    const y2 = toPos.y;
    const my = (y1 + y2) / 2;
    return `M ${x1} ${y1} C ${x1} ${my}, ${x2} ${my}, ${x2} ${y2}`;
  }

  function applyViewportTransform() {
    const vp = $("treeViewport");
    if (vp) {
      vp.setAttribute("transform", `translate(${state.transform.x},${state.transform.y}) scale(${state.transform.scale})`);
    }
    $("zoomLabel").textContent = Math.round(state.transform.scale * 100) + "%";
  }

  function fitTreeToCanvas() {
    const host = $("canvasHost");
    const positions = Object.values(state.nodePositions);
    if (!positions.length || !host) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of positions) {
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x + p.w);
      maxY = Math.max(maxY, p.y + p.h);
    }
    const cw = host.clientWidth || 700;
    const ch = host.clientHeight || 420;
    const pad = 36;
    const tw = Math.max(1, maxX - minX);
    const th = Math.max(1, maxY - minY);
    const scale = Math.max(0.28, Math.min(1.15, Math.min((cw - pad * 2) / tw, (ch - pad * 2) / th)));
    state.transform = {
      x: (cw - tw * scale) / 2 - minX * scale,
      y: (ch - th * scale) / 2 - minY * scale,
      scale,
    };
    applyViewportTransform();
  }

  function centerOnNode(nodeId) {
    const host = $("canvasHost");
    const pos = state.nodePositions[nodeId];
    if (!pos || !host) return;
    const cw = host.clientWidth || 700;
    const ch = host.clientHeight || 420;
    const scale = Math.max(0.75, state.transform.scale);
    state.transform = {
      x: cw / 2 - (pos.x + pos.w / 2) * scale,
      y: ch / 2 - (pos.y + pos.h / 2) * scale,
      scale,
    };
    applyViewportTransform();
  }

  function selectNode(nodeId) {
    state.selectedNodeId = nodeId;
    renderTreeCanvas();
    renderInspector();
    fetchNodeDetail(nodeId);
  }

  function toggleCompare(nodeId) {
    const idx = state.compareIds.indexOf(nodeId);
    if (idx >= 0) {
      state.compareIds.splice(idx, 1);
    } else {
      if (state.compareIds.length >= 4) {
        state.compareIds.shift();
      }
      state.compareIds.push(nodeId);
    }
    renderTopBar();
    renderTreeCanvas();
    renderCompareTab();
    renderOverviewDetailTab();
  }

  /* ---------------- Right Inspector Tabs ---------------- */
  function renderInspector() {
    renderOverviewDetailTab();
    renderCriticTab();
    renderCompareTab();
    renderHitlTab();
  }

  function renderOverviewDetailTab() {
    const el = $("tab-overview");
    const d = state.data;
    const nid = state.selectedNodeId;
    if (!d || !nid || !d.nodes[nid]) {
      el.innerHTML = `<div class="section-card muted">请点击左侧探索树中的任意节点查看详细方案与结果对比。</div>`;
      return;
    }
    const n = d.nodes[nid];
    const detail = state.nodeDetailCache[nid];
    const stMeta = STATUS_META[n.status] || { label: n.status || "-", cls: "pill-muted" };
    const inCmp = state.compareIds.includes(nid);
    const parentBtn = n.parent_id && d.nodes[n.parent_id]
      ? `<button class="btn btn-ghost btn-xs" id="btnJumpParent">↑ 父节点 (${escapeHtml(n.parent_id)})</button>`
      : "";

    const extraBadges = [];
    if (n.is_baseline) extraBadges.push(`<span class="badge badge-accent">Baseline</span>`);
    if (n.is_champion) extraBadges.push(`<span class="badge badge-good">🏆 当前最优</span>`);
    if (n.human_priority) extraBadges.push(`<span class="badge badge-warn">📌 人类优先</span>`);
    if (n.human_stage_b_requested) extraBadges.push(`<span class="badge badge-purple">🚀 已请求 Stage-B</span>`);
    if (n.unconverged_or_grokking_flag) extraBadges.push(`<span class="badge badge-warn">⚡ 未收敛/预顿悟</span>`);
    if (n.serendipity_flag) extraBadges.push(`<span class="badge badge-parked">🌟 意外发现</span>`);
    if (n.revisit_count > 0) extraBadges.push(`<span class="badge badge-parked">回炉 ×${n.revisit_count}</span>`);

    const pDeltaCls = n.delta_vs_baseline > 0 ? "style='color:var(--good)'" : (n.delta_vs_baseline < 0 ? "style='color:var(--bad)'" : "");
    const parDeltaCls = n.delta_vs_parent > 0 ? "style='color:var(--good)'" : (n.delta_vs_parent < 0 ? "style='color:var(--bad)'" : "");

    const slices = n.slice_comparisons || [];
    const maxAbsSlice = Math.max(0.0001, ...slices.map((s) => Math.abs(Number(s.delta_vs_baseline || 0))));
    const sliceRows = slices.map((s) => {
      const db = s.delta_vs_baseline;
      const dp = s.delta_vs_parent;
      const dbColor = db > 0 ? "var(--good)" : (db < 0 ? "var(--bad)" : "var(--text-muted)");
      const dpColor = dp > 0 ? "var(--good)" : (dp < 0 ? "var(--bad)" : "var(--text-muted)");
      const barPct = db !== null && db !== undefined ? Math.min(100, Math.round((Math.abs(db) / maxAbsSlice) * 100)) : 0;
      const dirArrow = s.direction === "minimize" ? "↓" : "↑";
      return `
        <tr>
          <td>
            <span class="mono">${escapeHtml(s.name)}</span>
            <span class="muted">${dirArrow}</span>
            ${s.is_slice_champion ? '<span class="badge badge-good">切片冠军</span>' : ""}
          </td>
          <td class="num">${fmtNum(s.value)}</td>
          <td class="num" style="color:${dbColor}">
            <div class="delta-bar-wrap">
              <span>${fmtDelta(db)}</span>
              <span class="delta-bar-track"><span class="delta-bar-fill" style="width:${barPct}%;background:${dbColor}"></span></span>
            </div>
          </td>
          <td class="num" style="color:${dpColor}">${fmtDelta(dp)}</td>
        </tr>
      `;
    }).join("");

    const hist = n.run_history || [];
    const histChartHtml = hist.length >= 2 ? renderRunHistoryChart(hist, d.primary_metric) : "";
    const histRows = hist.map((h, i) => `
      <tr>
        <td class="num">#${i + 1}</td>
        <td class="mono">${escapeHtml(h.run_id || "-")}</td>
        <td class="num">${escapeHtml(h.epochs_completed ?? "-")}</td>
        <td class="num">${fmtNum(h.primary_metric)}</td>
        <td class="num" style="color:${h.delta_vs_baseline > 0 ? "var(--good)" : (h.delta_vs_baseline < 0 ? "var(--bad)" : "var(--text-muted)")}">${fmtDelta(h.delta_vs_baseline)}</td>
      </tr>
    `).join("");

    const diagHtml = detail
      ? `<details class="section-card"><summary class="section-title" style="cursor:pointer">原始 Diagnostics 与 Git Commit 摘要</summary>
           ${detail.git_stat ? `<div class="field-label">Git Commit Stat (${escapeHtml(n.commit || "-")})</div><pre class="code-block">${escapeHtml(detail.git_stat)}</pre>` : ""}
           <div class="field-label">Diagnostics JSON ${detail.diagnostics_truncated ? "(前 40KB 预览)" : ""}</div>
           <pre class="code-block">${escapeHtml(detail.diagnostics_preview || "{}")}</pre>
         </details>`
      : `<div class="section-card muted">正在加载原始 Diagnostics 与 Commit 信息…</div>`;

    el.innerHTML = `
      <div class="node-hero">
        <div>
          <div class="badge-row">
            <span class="mono muted">${escapeHtml(nid)}</span>
            <span class="pill ${stMeta.cls}">${escapeHtml(stMeta.label)}</span>
            <span class="pill pill-muted">Stage ${escapeHtml(n.stage || "A")} · Tier ${escapeHtml(n.tier || 1)}</span>
            ${extraBadges.join("")}
          </div>
          <h2>${escapeHtml(tr(n.title || nid))}</h2>
        </div>
        <div class="toolbar-group">
          ${parentBtn}
          <button class="btn btn-sm ${inCmp ? "btn-primary" : "btn-ghost"}" id="btnToggleDetailCmp">${inCmp ? "✓ 已在对比" : "+ 加入对比"}</button>
          <button class="btn btn-sm btn-primary" id="btnQuickGuideNode">HITL 指导</button>
        </div>
      </div>

      <div class="metrics-grid-4">
        <div class="metric-box">
          <div class="k">${escapeHtml(d.primary_metric)} (${d.direction === "minimize" ? "越低越好" : "越高越好"})</div>
          <div class="v">${fmtNum(n.primary_value)}</div>
        </div>
        <div class="metric-box">
          <div class="k">vs Baseline Δ</div>
          <div class="v" ${pDeltaCls}>${n.is_baseline ? "基准线" : fmtDelta(n.delta_vs_baseline)}</div>
        </div>
        <div class="metric-box">
          <div class="k">vs 父节点 Δ</div>
          <div class="v" ${parDeltaCls}>${fmtDelta(n.delta_vs_parent)}</div>
        </div>
        <div class="metric-box">
          <div class="k">Stage-B / Critic</div>
          <div class="v" style="font-size:12.5px">${escapeHtml(zhVerdict(n.critic_verdict))} ${n.approve_stage_b ? "· 可进B" : ""}</div>
        </div>
      </div>

      <div class="section-card">
        <h4 class="section-title">方案设计卡 (Design &amp; Falsification)</h4>
        <div class="kv-list">
          <div class="kv-k">核心假设</div><div class="kv-v">${escapeHtml(tr(n.hypothesis) || "-")}</div>
          <div class="kv-k">针对瓶颈</div><div class="kv-v">${escapeHtml(tr(n.bottleneck) || "-")}</div>
          <div class="kv-k">预期信号</div><div class="kv-v">${escapeHtml(tr(n.expected_signature) || "-")}</div>
          <div class="kv-k">证伪条件</div><div class="kv-v">${escapeHtml(tr(n.falsification) || "-")}</div>
          ${(n.coupled_components || []).length ? `<div class="kv-k">协同组件对</div><div class="kv-v mono">${escapeHtml(n.coupled_components.join(", "))}</div>` : ""}
          ${n.calibration_bracket ? `<div class="kv-k">原生校准区间</div><div class="kv-v mono">${escapeHtml(n.calibration_bracket)}</div>` : ""}
          ${n.inspiration_card ? `<div class="kv-k">关联文献卡</div><div class="kv-v mono">${escapeHtml(n.inspiration_card)}</div>` : ""}
          ${n.slice_evidence ? `<div class="kv-k">切片证据</div><div class="kv-v">${escapeHtml(tr(n.slice_evidence))}</div>` : ""}
          ${n.scaling_evidence ? `<div class="kv-k">尺度斜率证据</div><div class="kv-v">${escapeHtml(tr(n.scaling_evidence))}</div>` : ""}
          ${n.serendipity_note ? `<div class="kv-k">意外发现备注</div><div class="kv-v">${escapeHtml(tr(n.serendipity_note))}</div>` : ""}
          ${(n.unconverged_reasons || []).length ? `<div class="kv-k">预顿悟/未收敛</div><div class="kv-v">${escapeHtml(n.unconverged_reasons.join("；"))}</div>` : ""}
          ${n.reopen_rationale ? `<div class="kv-k">回炉原因</div><div class="kv-v">${escapeHtml(tr(n.reopen_rationale))}</div>` : ""}
          ${n.human_note ? `<div class="kv-k">最新人工注记</div><div class="kv-v" style="color:var(--accent);font-weight:600">${escapeHtml(tr(n.human_note))}</div>` : ""}
        </div>
      </div>

      <div class="section-card">
        <h4 class="section-title">全量诊断切片对比 (${slices.length} 项)</h4>
        ${slices.length
          ? `<table class="data-table"><thead><tr><th>切片指标</th><th class="num">当前值</th><th class="num">vs Baseline Δ</th><th class="num">vs 父节点 Δ</th></tr></thead><tbody>${sliceRows}</tbody></table>`
          : `<div class="muted">暂无切片指标记录。</div>`}
      </div>

      ${hist.length ? `
        <div class="section-card">
          <h4 class="section-title">纵向训练轨迹 (run_history: ${hist.length} 次)</h4>
          ${histChartHtml}
          <table class="data-table"><thead><tr><th class="num">次</th><th>Run ID</th><th class="num">Epochs</th><th class="num">主指标</th><th class="num">vs Base Δ</th></tr></thead><tbody>${histRows}</tbody></table>
        </div>` : ""}

      ${diagHtml}
    `;

    const jb = $("btnJumpParent");
    if (jb) jb.addEventListener("click", () => { centerOnNode(n.parent_id); selectNode(n.parent_id); });
    $("btnToggleDetailCmp").addEventListener("click", () => toggleCompare(nid));
    $("btnQuickGuideNode").addEventListener("click", () => switchTab("hitl"));
  }

  function renderRunHistoryChart(hist, metricName) {
    const pts = hist
      .map((h, i) => ({ x: i, ep: h.epochs_completed ?? (i + 1), v: Number(h.primary_metric) }))
      .filter((p) => !Number.isNaN(p.v));
    if (pts.length < 2) return "";
    const w = 420, h = 110, padL = 44, padR = 16, padT = 14, padB = 22;
    const minV = Math.min(...pts.map((p) => p.v));
    const maxV = Math.max(...pts.map((p) => p.v));
    const spanV = Math.max(1e-6, maxV - minV);
    const coords = pts.map((p, i) => {
      const px = padL + (i / (pts.length - 1)) * (w - padL - padR);
      const py = padT + (1 - (p.v - minV) / spanV) * (h - padT - padB);
      return { px, py, p };
    });
    const poly = coords.map((c) => `${c.px.toFixed(1)},${c.py.toFixed(1)}`).join(" ");
    const dots = coords.map((c) => `
      <circle cx="${c.px.toFixed(1)}" cy="${c.py.toFixed(1)}" r="3.6" fill="var(--accent)"></circle>
      <text x="${c.px.toFixed(1)}" y="${h - 6}" font-size="10" text-anchor="middle" fill="var(--text-muted)">ep${escapeHtml(c.p.ep)}</text>
    `).join("");
    return `
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;max-height:125px;margin-bottom:8px;background:var(--surface);border:1px solid var(--border);border-radius:8px;">
        <text x="6" y="18" font-size="10" fill="var(--text-muted)">${fmtNum(maxV)}</text>
        <text x="6" y="${h - 22}" font-size="10" fill="var(--text-muted)">${fmtNum(minV)}</text>
        <text x="${w - 8}" y="14" font-size="10" text-anchor="end" fill="var(--text-muted)">${escapeHtml(metricName)}</text>
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.2" points="${poly}"></polyline>
        ${dots}
      </svg>
    `;
  }

  function renderCriticTab() {
    const el = $("tab-critic");
    const d = state.data;
    const nid = state.selectedNodeId;
    if (!d || !nid || !d.nodes[nid]) {
      el.innerHTML = `<div class="section-card muted">请先选择一个节点。</div>`;
      return;
    }
    const n = d.nodes[nid];
    const detail = state.nodeDetailCache[nid];
    const scores = n.critic_scores || {};
    const scoreKeys = Object.keys(scores);
    const scoreHtml = scoreKeys.length
      ? scoreKeys.map((k) => {
          const val = Number(scores[k] || 0);
          const pct = Math.max(0, Math.min(100, (val / 5) * 100));
          return `
            <div class="score-row">
              <span class="score-name">${escapeHtml(SCORE_DIM_ZH[k] || k)}</span>
              <span class="score-track"><span class="score-fill" style="width:${pct}%"></span></span>
              <span class="mono" style="width:34px;text-align:right">${fmtNum(val, 2)}</span>
            </div>
          `;
        }).join("")
      : `<div class="muted">暂无 Critic 分项评分。</div>`;

    const reviewsFull = (detail && detail.reviews_full) || [];
    const revHtml = reviewsFull.length
      ? reviewsFull.map((r) => `
          <div class="section-card">
            <div class="section-title">
              <span>Wave ${escapeHtml(r.wave)} · 裁决 <code>${escapeHtml(zhVerdict(r.verdict))}</code></span>
              <span class="muted" style="font-weight:400;font-size:11px">${escapeHtml(r.timestamp || "")}</span>
            </div>
            <div class="md-view">${state.langMode === "zh" && (r.rationale || r.directive) && (tr(r.rationale) !== r.rationale || tr(r.directive) !== r.directive)
              ? renderSimpleMarkdown("**评审理由：** " + tr(r.rationale || "") + "\n\n**探索指令：** " + tr(r.directive || ""))
              : renderSimpleMarkdown(r.content || ("**评审理由：** " + (r.rationale || "") + "\n\n**探索指令：** " + (r.directive || "")))}</div>
          </div>
        `).join("")
      : `<div class="section-card muted">${n.critic_rationale ? escapeHtml(tr(n.critic_rationale)) : "该节点尚无 Critic 评审文件记录。"}</div>`;

    const litDoc = detail && detail.inspiration_card_doc;
    const litHtml = litDoc
      ? `<div class="section-card">
           <h4 class="section-title">关联灵感卡片: ${escapeHtml(litDoc.name)}</h4>
           <div class="md-view">${renderSimpleMarkdown(litDoc.content)}</div>
         </div>`
      : "";

    el.innerHTML = `
      <div class="section-card">
        <h4 class="section-title">Critic 裁决与评分 (${escapeHtml(nid)})</h4>
        <div class="badge-row" style="margin-bottom:8px">
          <span class="pill pill-accent">裁决: ${escapeHtml(n.critic_verdict ? zhVerdict(n.critic_verdict) : "待评审")}</span>
          <span class="pill ${n.fidelity_verified ? "pill-good" : "pill-muted"}">保真核验: ${n.fidelity_verified ? "已通过" : "未标记"}</span>
          <span class="pill ${n.approve_stage_b ? "pill-purple" : "pill-muted"}">Stage-B: ${n.approve_stage_b ? "已批准" : "未批准"}</span>
        </div>
        ${scoreHtml}
        ${n.critic_rationale ? `<div style="margin-top:8px"><strong>评审依据：</strong>${escapeHtml(tr(n.critic_rationale))}</div>` : ""}
        ${n.critic_directive ? `<div style="margin-top:6px"><strong>最新指令：</strong>${escapeHtml(tr(n.critic_directive))}</div>` : ""}
      </div>
      ${revHtml}
      ${litHtml}
    `;
  }

  function renderCompareTab() {
    const el = $("tab-compare");
    const d = state.data;
    if (!d) { el.innerHTML = ""; return; }
    const nodes = d.nodes || {};
    const cmpNodes = state.compareIds.map((id) => nodes[id]).filter(Boolean);

    const chips = cmpNodes.map((n) => `
      <span class="pill pill-accent">
        ${escapeHtml(n.node_id)}
        <button class="btn-xs" style="border:none;background:none;color:inherit;cursor:pointer;padding:0 2px" data-rm-cmp="${escapeHtml(n.node_id)}">✕</button>
      </span>
    `).join("");

    let bodyHtml = "";
    if (!cmpNodes.length) {
      bodyHtml = `<div class="section-card muted">在左侧方案树点击节点右上角的 <b>+对比</b> 按钮（可选 2–4 个节点）即可生成论文级横向对比表与切片柱状图。</div>`;
    } else {
      const pk = d.primary_metric;
      const dir = d.direction;
      const bestPrim = pickBestValue(cmpNodes.map((n) => n.primary_value), dir);

      const allSliceNames = Array.from(
        new Set(cmpNodes.flatMap((n) => (n.slice_comparisons || []).map((s) => s.name)))
      ).sort();

      const headerCols = cmpNodes.map((n) => `<th class="num">${escapeHtml(n.node_id)}<br/><span style="font-weight:400">S${escapeHtml(n.stage)}/T${escapeHtml(n.tier)}</span></th>`).join("");
      const primCells = cmpNodes.map((n) => {
        const v = n.primary_value;
        const isBest = bestPrim !== null && v !== null && Number(v) === bestPrim;
        return `<td class="num ${isBest ? "best-cell" : ""}">${fmtNum(v)}<br/><span style="font-size:10.5px">${n.is_baseline ? "基准" : fmtDelta(n.delta_vs_baseline)}</span></td>`;
      }).join("");

      const sliceTableRows = allSliceNames.map((sname) => {
        const entries = cmpNodes.map((n) => (n.slice_comparisons || []).find((x) => x.name === sname));
        const sDir = (entries.find(Boolean) || {}).direction || "maximize";
        const bestS = pickBestValue(entries.map((e) => (e ? e.value : null)), sDir);
        const tds = entries.map((e) => {
          if (!e) return `<td class="num">-</td>`;
          const isB = bestS !== null && Number(e.value) === bestS;
          return `<td class="num ${isB ? "best-cell" : ""}">${fmtNum(e.value)}<br/><span style="font-size:10px">${fmtDelta(e.delta_vs_baseline)}</span></td>`;
        }).join("");
        return `<tr><td><span class="mono">${escapeHtml(sname)}</span> ${sDir === "minimize" ? "↓" : "↑"}</td>${tds}</tr>`;
      }).join("");

      const sliceChartHtml = allSliceNames.length
        ? renderCompareSliceChart(cmpNodes, allSliceNames)
        : "";

      bodyHtml = `
        <div class="section-card" style="overflow-x:auto">
          <h4 class="section-title">主指标与方案要素横向对比</h4>
          <table class="data-table">
            <thead><tr><th>维度</th>${headerCols}</tr></thead>
            <tbody>
              <tr><td><strong>${escapeHtml(pk)}</strong> ${dir === "minimize" ? "↓" : "↑"}</td>${primCells}</tr>
              <tr><td>状态 / 裁决</td>${cmpNodes.map((n) => `<td class="num">${escapeHtml((STATUS_META[n.status] || {}).label || n.status)}<br/><span style="font-size:10.5px">${escapeHtml(zhVerdict(n.critic_verdict))}</span></td>`).join("")}</tr>
              <tr><td>最近 Epochs</td>${cmpNodes.map((n) => {
                const lastH = (n.run_history || []).slice(-1)[0];
                return `<td class="num">${escapeHtml(lastH ? (lastH.epochs_completed ?? "-") : "-")}</td>`;
              }).join("")}</tr>
              <tr><td>核心假设</td>${cmpNodes.map((n) => `<td style="max-width:160px;font-size:11px">${escapeHtml(tr(n.hypothesis || "-").slice(0, 75))}</td>`).join("")}</tr>
            </tbody>
          </table>
        </div>
        ${allSliceNames.length ? `
          <div class="section-card" style="overflow-x:auto">
            <h4 class="section-title">诊断切片横向对比（高亮为行内最优）</h4>
            ${sliceChartHtml}
            <table class="data-table"><thead><tr><th>切片</th>${headerCols}</tr></thead><tbody>${sliceTableRows}</tbody></table>
          </div>` : ""}
      `;
    }

    el.innerHTML = `
      <div class="section-card">
        <div class="section-title">
          <span>对比篮（最多 4 个节点）</span>
          <div class="toolbar-group">
            <button id="btnAddBaseCmp" class="btn btn-ghost btn-xs">+Baseline</button>
            <button id="btnAddChampCmp" class="btn btn-ghost btn-xs">+最优</button>
            <button id="btnClearCmp" class="btn btn-ghost btn-xs">清空</button>
          </div>
        </div>
        <div class="badge-row">${chips || '<span class="muted">尚未选择对比节点</span>'}</div>
      </div>
      ${bodyHtml}
    `;

    el.querySelectorAll("[data-rm-cmp]").forEach((btn) => {
      btn.addEventListener("click", () => toggleCompare(btn.dataset.rmCmp));
    });
    $("btnAddBaseCmp").addEventListener("click", () => {
      const bId = Object.keys(nodes).find((k) => nodes[k].is_baseline);
      if (bId && !state.compareIds.includes(bId)) toggleCompare(bId);
    });
    $("btnAddChampCmp").addEventListener("click", () => {
      if (d.champion_node_id && !state.compareIds.includes(d.champion_node_id)) toggleCompare(d.champion_node_id);
    });
    $("btnClearCmp").addEventListener("click", () => {
      state.compareIds = [];
      renderTopBar();
      renderTreeCanvas();
      renderCompareTab();
    });
  }

  function pickBestValue(vals, dir) {
    const nums = vals.filter((v) => v !== null && v !== undefined && !Number.isNaN(Number(v))).map(Number);
    if (!nums.length) return null;
    return dir === "minimize" ? Math.min(...nums) : Math.max(...nums);
  }

  function renderCompareSliceChart(cmpNodes, sliceNames) {
    const palette = ["var(--accent)", "var(--good)", "var(--purple)", "var(--warn)"];
    const shownSlices = sliceNames.slice(0, 8);
    if (!shownSlices.length || !cmpNodes.length) return "";
    const w = 440, h = 150, padL = 38, padR = 12, padT = 26, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const zeroY = padT + plotH / 2;

    const deltas = [];
    for (const s of shownSlices) {
      for (const n of cmpNodes) {
        const hit = (n.slice_comparisons || []).find((x) => x.name === s);
        if (hit && hit.delta_vs_baseline !== null && hit.delta_vs_baseline !== undefined) {
          deltas.push(Number(hit.delta_vs_baseline));
        }
      }
    }
    if (!deltas.length) return "";
    const maxAbs = Math.max(0.001, ...deltas.map((x) => Math.abs(x)));
    const groupW = plotW / shownSlices.length;
    const barW = Math.max(4, Math.min(16, (groupW - 8) / cmpNodes.length));

    const legend = cmpNodes.map((n, idx) => `
      <g transform="translate(${padL + idx * 100}, 12)">
        <rect width="8" height="8" rx="2" fill="${palette[idx % palette.length]}"></rect>
        <text x="12" y="8" font-size="9.5" fill="var(--text-muted)">${escapeHtml(n.node_id.slice(0, 12))}</text>
      </g>
    `).join("");

    const bars = [];
    shownSlices.forEach((sname, gi) => {
      const gx = padL + gi * groupW + 4;
      cmpNodes.forEach((n, ni) => {
        const hit = (n.slice_comparisons || []).find((x) => x.name === sname);
        const dv = hit && hit.delta_vs_baseline !== null && hit.delta_vs_baseline !== undefined
          ? Number(hit.delta_vs_baseline) : 0;
        const bh = (Math.abs(dv) / maxAbs) * (plotH / 2 - 4);
        const by = dv >= 0 ? zeroY - bh : zeroY;
        const bx = gx + ni * (barW + 2);
        bars.push(`<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1.5, bh).toFixed(1)}" rx="2" fill="${palette[ni % palette.length]}"><title>${escapeHtml(n.node_id)} | ${escapeHtml(sname)}: Δ ${fmtDelta(dv)}</title></rect>`);
      });
      const lbl = sname.length > 9 ? sname.slice(0, 8) + "…" : sname;
      bars.push(`<text x="${(gx + (cmpNodes.length * (barW + 2)) / 2).toFixed(1)}" y="${h - 10}" font-size="9" text-anchor="middle" fill="var(--text-muted)">${escapeHtml(lbl)}</text>`);
    });

    return `
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;max-height:165px;margin-bottom:8px;background:var(--surface);border:1px solid var(--border);border-radius:8px;">
        ${legend}
        <line x1="${padL}" y1="${zeroY}" x2="${w - padR}" y2="${zeroY}" stroke="var(--border-strong)" stroke-dasharray="3 2"></line>
        <text x="4" y="${padT + 8}" font-size="9" fill="var(--good)">+${fmtNum(maxAbs, 3)}</text>
        <text x="4" y="${h - padB}" font-size="9" fill="var(--bad)">-${fmtNum(maxAbs, 3)}</text>
        ${bars.join("")}
      </svg>
    `;
  }

  function renderHitlTab() {
    const el = $("tab-hitl");
    const d = state.data;
    if (!d) { el.innerHTML = ""; return; }
    const nid = state.selectedNodeId;
    const node = nid ? d.nodes[nid] : null;
    const directives = d.human_directives || [];

    const dirItems = directives.length
      ? directives.map((item) => {
          const st = item.status || "active";
          const stBadge = st === "active"
            ? (item.consumed_wave !== null && item.consumed_wave !== undefined
                ? `<span class="badge badge-accent">常驻生效 (W${item.consumed_wave})</span>`
                : `<span class="badge badge-warn">待下一波注入</span>`)
            : (st === "consumed"
                ? `<span class="badge badge-good">已消费 (W${item.consumed_wave ?? "?"})</span>`
                : `<span class="badge badge-muted">已取消</span>`);
          const toggleBtn = st === "active"
            ? `<button class="btn btn-ghost btn-xs" data-dir-id="${escapeHtml(item.id)}" data-dir-next="cancelled">取消</button>`
            : `<button class="btn btn-ghost btn-xs" data-dir-id="${escapeHtml(item.id)}" data-dir-next="active">重新激活</button>`;
          return `
            <div class="directive-item">
              <div class="directive-head">
                <div class="badge-row">
                  ${stBadge}
                  <span class="pill pill-muted">${escapeHtml(ACTION_ZH[item.action] || item.action)}</span>
                  <span class="mono">${escapeHtml(item.node_id || "GLOBAL")}</span>
                </div>
                ${toggleBtn}
              </div>
              <div class="directive-text">${escapeHtml(item.text)}</div>
              <div class="directive-meta">
                <span>优先级: ${escapeHtml(item.priority || "high")}${item.sticky ? " · 常驻" : ""}</span>
                <span>${escapeHtml(item.created_at || "")}</span>
              </div>
            </div>
          `;
        }).join("")
      : `<div class="muted">暂无 HITL 指令记录。下发后的指令将在下一波 Critic / Strategy / Builder 回合以最高优先级自动注入。</div>`;

    el.innerHTML = `
      <div class="section-card">
        <h4 class="section-title">针对当前节点快捷操作 ${node ? `<span class="mono">(${escapeHtml(nid)})</span>` : ""}</h4>
        ${node ? `
          <div class="quick-actions">
            <button id="btnHitlPrioritize" class="btn btn-primary btn-sm">📌 设为优先探索方向</button>
            <button id="btnHitlStageB" class="btn btn-sm">🚀 请求关注 Stage-B</button>
            <button id="btnHitlPrune" class="btn btn-danger btn-sm" ${node.is_baseline ? "disabled" : ""}>✂️ 人工停探/剪枝</button>
          </div>
          <p class="muted" style="margin:8px 0 0;font-size:11.5px">注：网页端不直接强杀正在运行中的 GPU 进程；以上操作会安全更新 NAS 探索树并在下一波立刻生效。</p>
        ` : `<div class="muted">请先点击左侧节点。</div>`}
      </div>

      <div class="section-card">
        <h4 class="section-title">发送结构化指导意见</h4>
        <div class="field-row" style="margin-top:0">
          <label class="field-label inline">作用范围
            <select id="hitlScope" class="select-sm">
              ${node ? `<option value="node" selected>当前节点 (${escapeHtml(nid)})</option>` : ""}
              <option value="global" ${node ? "" : "selected"}>全局（整个项目）</option>
            </select>
          </label>
          <label class="field-label inline">优先级
            <select id="hitlPriority" class="select-sm">
              <option value="high" selected>高优</option>
              <option value="normal">普通</option>
            </select>
          </label>
        </div>
        <label class="field-label" for="hitlText">指导内容</label>
        <textarea id="hitlText" class="textarea" rows="3" placeholder="写明你想让 Codex 下一轮沿哪个机理探索、需要验证什么假设或避开什么方向…"></textarea>
        <div class="field-row">
          <label class="toggle-chip"><input id="hitlSticky" type="checkbox" /><span>多波常驻 (Sticky)</span></label>
          <button id="btnSubmitHitl" class="btn btn-primary btn-sm">提交指导到 NAS</button>
        </div>
      </div>

      <div class="section-card">
        <h4 class="section-title">HITL 指令队列 (${directives.length})</h4>
        ${dirItems}
      </div>
    `;

    const pBtn = $("btnHitlPrioritize");
    if (pBtn) pBtn.addEventListener("click", () => submitNodeDirective("prioritize", nid, $("hitlText").value.trim() || `请优先深入探索节点 ${nid}。`));
    const sbBtn = $("btnHitlStageB");
    if (sbBtn) sbBtn.addEventListener("click", () => submitNodeDirective("request_stage_b", nid, $("hitlText").value.trim() || `人类专家请求重点评估节点 ${nid} 的 Stage-B 晋级证据。`));
    const prBtn = $("btnHitlPrune");
    if (prBtn) prBtn.addEventListener("click", () => {
      if (confirm(`确定要将节点 ${nid} 标记为人工剪枝 (KILL/pruned) 吗？`)) {
        submitNodeDirective("prune", nid, $("hitlText").value.trim() || `人类专家决定停止探索节点 ${nid}。`);
      }
    });
    $("btnSubmitHitl").addEventListener("click", () => {
      const txt = $("hitlText").value.trim();
      if (!txt) { toast("请先输入指导内容", "err"); return; }
      const targetNid = $("hitlScope").value === "node" ? nid : "";
      submitNodeDirective("guide", targetNid, txt, $("hitlPriority").value, $("hitlSticky").checked);
    });
    el.querySelectorAll("[data-dir-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await apiFetch("/api/hitl/directive/status", {
            method: "POST",
            body: JSON.stringify({
              project: state.currentProject,
              directive_id: btn.dataset.dirId,
              status: btn.dataset.dirNext,
            }),
          });
          toast("指令状态已更新");
          await loadProjectState(state.currentProject);
        } catch (err) {
          toast(err.message, "err");
        }
      });
    });
  }

  async function submitNodeDirective(action, nodeId, text, priority = "high", sticky = false) {
    try {
      await apiFetch("/api/hitl/directive", {
        method: "POST",
        body: JSON.stringify({
          project: state.currentProject,
          action,
          node_id: nodeId || "",
          text,
          priority,
          sticky,
        }),
      });
      toast("已写入 NAS HITL 指令，下一波自动生效");
      await loadProjectState(state.currentProject);
    } catch (err) {
      toast(err.message, "err");
    }
  }

  /* ---------------- Bottom Full-Width Reserve Pool Dock ---------------- */
  function renderReserveDock() {
    const d = state.data;
    const pool = (d && d.reserve_pool) || { capacity: 5, parked: [], revisiting: [], evicted: [] };
    const parked = pool.parked || [];
    const rev = pool.revisiting || [];
    const evicted = pool.evicted || [];

    $("reserveCapacityBadge").textContent = `${parked.length} / ${pool.capacity || 5} 槽位`;
    $("countParked").textContent = String(parked.length);
    $("countRevisiting").textContent = String(rev.length);
    $("countEvicted").textContent = String(evicted.length);

    const listEl = $("reserveList");
    const items = state.reserveTab === "parked" ? parked : (state.reserveTab === "revisiting" ? rev : evicted);
    if (!items.length) {
      listEl.innerHTML = `<div class="reserve-empty">当前「${state.reserveTab === "parked" ? "候选池中" : state.reserveTab === "revisiting" ? "已提拔回炉" : "已淘汰出池"}」暂无方法节点。</div>`;
      return;
    }

    listEl.innerHTML = items.map((item) => {
      const reasonZh = PARK_REASON_ZH[item.park_reason] || item.park_reason || "保留候选";
      const dCls = item.delta_vs_baseline > 0 ? "color:var(--good)" : (item.delta_vs_baseline < 0 ? "color:var(--bad)" : "color:var(--text-muted)");
      const sliceBadges = (item.slice_highlights || []).slice(0, 2).map((s) =>
        `<span class="pill pill-muted">${escapeHtml(s.name)}: ${fmtDelta(s.delta_vs_baseline)}</span>`
      ).join("");
      const canPromote = ["parked", "evicted_from_reserve", "revisiting"].includes(item.status);
      const promoLabel = item.status === "revisiting" ? "更新探索指导" : "✨ 设为探索方向";

      return `
        <article class="reserve-card">
          <div>
            <div class="reserve-card-top">
              <span class="mono" style="font-weight:700;font-size:12px">${escapeHtml(item.node_id)}</span>
              <div class="badge-row">
                <span class="badge badge-parked">${escapeHtml(reasonZh)}</span>
                <span class="badge badge-muted">P=${fmtNum(item.park_priority, 1)} · 回炉${item.revisit_count}/1</span>
              </div>
            </div>
            <div class="reserve-card-title" title="${escapeHtml(tr(item.title))}">${escapeHtml(tr(item.title))}</div>
            <div class="reserve-card-meta">
              <span class="mono">主指标: <b>${fmtNum(item.primary_value)}</b> <span style="${dCls}">(${fmtDelta(item.delta_vs_baseline)})</span></span>
              ${sliceBadges}
            </div>
            <div class="reserve-card-trigger" title="${escapeHtml(tr(item.reopen_trigger || item.hypothesis))}">
              回炉触发: ${escapeHtml(tr(item.reopen_trigger || item.hypothesis) || "-")}
            </div>
          </div>
          <div class="reserve-card-actions">
            <button class="btn btn-ghost btn-xs" data-pool-locate="${escapeHtml(item.node_id)}">🔍 在树中定位</button>
            ${canPromote ? `<button class="btn btn-primary btn-xs" data-pool-promote="${escapeHtml(item.node_id)}">${promoLabel}</button>` : ""}
          </div>
        </article>
      `;
    }).join("");

    listEl.querySelectorAll("[data-pool-locate]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.poolLocate;
        centerOnNode(id);
        selectNode(id);
      });
    });
    listEl.querySelectorAll("[data-pool-promote]").forEach((btn) => {
      btn.addEventListener("click", () => openPromoteModal(btn.dataset.poolPromote));
    });
  }

  function openPromoteModal(nodeId) {
    const pool = (state.data && state.data.reserve_pool) || {};
    const all = [...(pool.parked || []), ...(pool.evicted || []), ...(pool.revisiting || [])];
    const item = all.find((x) => x.node_id === nodeId);
    if (!item) return;
    state.promoteTargetId = nodeId;
    $("promoteSummary").innerHTML = `
      <div><b>节点：</b><span class="mono">${escapeHtml(nodeId)}</span> — ${escapeHtml(tr(item.title))}</div>
      <div><b>主指标 / 差值：</b><span class="mono">${fmtNum(item.primary_value)} (${fmtDelta(item.delta_vs_baseline)})</span> · <b>入池理由：</b>${escapeHtml(PARK_REASON_ZH[item.park_reason] || item.park_reason)}</div>
      <div><b>回炉条件：</b>${escapeHtml(tr(item.reopen_trigger) || "-")}</div>
    `;
    $("promoteText").value = item.human_note || `人工从候选池提拔节点 ${nodeId}：请将其设为下一波重点探索方向并围绕其假设进行验证。`;
    $("promoteModal").classList.remove("hidden");
  }

  /* ---------------- Docs Modal ---------------- */
  async function openDocsModal(kind = "mission", litName = "") {
    if (!state.currentProject) return;
    $("docsModal").classList.remove("hidden");
    $("docsTabs").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.doc === kind);
    });
    $("docsBody").innerHTML = `<div class="muted">加载中…</div>`;
    try {
      const url = `/api/doc?project=${encodeURIComponent(state.currentProject)}&kind=${encodeURIComponent(kind)}` + (litName ? `&name=${encodeURIComponent(litName)}` : "");
      const res = await apiFetch(url);
      const doc = res.data;
      if (kind === "literature" && !litName) {
        const files = doc.files || [];
        if (!files.length) {
          $("docsBody").innerHTML = `<div class="muted">该项目尚无文献灵感卡片。</div>`;
          return;
        }
        $("docsBody").innerHTML = files.map((f) => `
          <div class="section-card">
            <div class="section-title">
              <span class="mono">${escapeHtml(f.name)}</span>
              <button class="btn btn-ghost btn-xs" data-open-lit="${escapeHtml(f.name)}">查看全文</button>
            </div>
            <div class="muted" style="font-size:12px">${escapeHtml(f.preview || "")}</div>
          </div>
        `).join("");
        $("docsBody").querySelectorAll("[data-open-lit]").forEach((btn) => {
          btn.addEventListener("click", () => openDocsModal("literature", btn.dataset.openLit));
        });
      } else if (kind === "daemon_log") {
        $("docsBody").innerHTML = `<pre class="code-block">${escapeHtml(doc.content || "")}</pre>`;
      } else {
        $("docsBody").innerHTML = `<div class="md-view">${renderSimpleMarkdown(doc.content || "")}</div>`;
      }
    } catch (err) {
      $("docsBody").innerHTML = `<div class="badge badge-bad">${escapeHtml(err.message)}</div>`;
    }
  }

  /* ---------------- Tabs & Event Wiring ---------------- */
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + tabName));
  }

  function wireEvents() {
    $("projectSelect").addEventListener("change", (e) => {
      state.currentProject = e.target.value;
      state.selectedNodeId = null;
      state.compareIds = [];
      loadProjectState(state.currentProject, { fitIfFirst: true });
    });

    $("btnRefresh").addEventListener("click", () => loadProjectState(state.currentProject));
    $("btnLangMode").addEventListener("click", () => {
      state.langMode = state.langMode === "zh" ? "raw" : "zh";
      localStorage.setItem("ccf_ar_lang", state.langMode);
      renderAll();
    });
    $("btnTranslateZh").addEventListener("click", async () => {
      if (!state.currentProject || state.translating) return;
      state.translating = true;
      renderTopBar();
      try {
        const res = await apiFetch("/api/translate", {
          method: "POST",
          body: JSON.stringify({
            project: state.currentProject,
            model: "gpt-6.3-astra",
            effort: "low",
          }),
        });
        toast(`翻译完成：新增 ${res.translated || 0} 条（${res.model_used || "low"} 档，调用 ${res.calls || 0} 次）`);
        await loadProjectState(state.currentProject);
      } catch (err) {
        toast("翻译失败: " + err.message, "err");
      } finally {
        state.translating = false;
        renderTopBar();
      }
    });
    $("btnTheme").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("ccf_ar_theme", next);
    });
    const savedTheme = localStorage.getItem("ccf_ar_theme");
    if (savedTheme) document.documentElement.setAttribute("data-theme", savedTheme);

    const scheduleAutoRefresh = () => {
      if (state.autoRefreshTimer) clearInterval(state.autoRefreshTimer);
      if ($("autoRefreshChk").checked) {
        state.autoRefreshTimer = setInterval(() => {
          if (!document.hidden && state.currentProject) {
            loadProjectState(state.currentProject).catch(() => {});
          }
        }, 15000);
      }
    };
    $("autoRefreshChk").addEventListener("change", scheduleAutoRefresh);
    scheduleAutoRefresh();

    $("kpiChampBox").addEventListener("click", () => {
      const cid = state.data && state.data.champion_node_id;
      if (cid) { centerOnNode(cid); selectNode(cid); }
    });
    $("btnLocateChamp").addEventListener("click", () => {
      const cid = state.data && state.data.champion_node_id;
      if (cid) { centerOnNode(cid); selectNode(cid); }
      else toast("当前尚无已完成的最优候选节点", "err");
    });

    $("btnFit").addEventListener("click", fitTreeToCanvas);
    $("btnLayoutLR").addEventListener("click", () => setLayout("LR"));
    $("btnLayoutTB").addEventListener("click", () => setLayout("TB"));
    function setLayout(dir) {
      state.layoutDir = dir;
      $("btnLayoutLR").classList.toggle("active", dir === "LR");
      $("btnLayoutTB").classList.toggle("active", dir === "TB");
      renderTreeCanvas();
      fitTreeToCanvas();
    }

    $("treeFilters").querySelectorAll(".filter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        state.filterMode = chip.dataset.filter;
        $("treeFilters").querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("active", c === chip));
        renderTreeCanvas();
      });
    });
    $("nodeSearch").addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      renderTreeCanvas();
    });

    $("btnZoomIn").addEventListener("click", () => {
      state.transform.scale = Math.min(2.2, state.transform.scale * 1.15);
      applyViewportTransform();
    });
    $("btnZoomOut").addEventListener("click", () => {
      state.transform.scale = Math.max(0.25, state.transform.scale / 1.15);
      applyViewportTransform();
    });

    // SVG Pan & Wheel Zoom
    const svg = $("treeSvg");
    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const rect = svg.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const factor = ev.deltaY < 0 ? 1.1 : 0.91;
      const nextScale = Math.max(0.25, Math.min(2.3, state.transform.scale * factor));
      const ratio = nextScale / state.transform.scale;
      state.transform.x = mx - (mx - state.transform.x) * ratio;
      state.transform.y = my - (my - state.transform.y) * ratio;
      state.transform.scale = nextScale;
      applyViewportTransform();
    }, { passive: false });

    svg.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;
      state.isPanning = true;
      state.dragMoved = false;
      state.panStart = { x: ev.clientX - state.transform.x, y: ev.clientY - state.transform.y, cx: ev.clientX, cy: ev.clientY };
    });
    window.addEventListener("mousemove", (ev) => {
      if (!state.isPanning || !state.panStart) return;
      if (Math.hypot(ev.clientX - state.panStart.cx, ev.clientY - state.panStart.cy) > 4) {
        state.dragMoved = true;
      }
      state.transform.x = ev.clientX - state.panStart.x;
      state.transform.y = ev.clientY - state.panStart.y;
      applyViewportTransform();
    });
    window.addEventListener("mouseup", () => {
      state.isPanning = false;
      setTimeout(() => { state.dragMoved = false; }, 0);
    });

    // Draggable vertical splitter
    const splitter = $("vSplitter");
    const inspector = $("inspectorPane");
    let resizing = false;
    splitter.addEventListener("mousedown", () => {
      resizing = true;
      splitter.classList.add("dragging");
    });
    window.addEventListener("mousemove", (ev) => {
      if (!resizing) return;
      const ws = $("workspace").getBoundingClientRect();
      const rightW = Math.max(340, Math.min(ws.width - 340, ws.right - ev.clientX));
      inspector.style.width = rightW + "px";
    });
    window.addEventListener("mouseup", () => {
      if (resizing) {
        resizing = false;
        splitter.classList.remove("dragging");
      }
    });

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.tab));
    });
    $("btnOpenCompare").addEventListener("click", () => switchTab("compare"));

    // Bottom Dock Controls
    $("reserveTabs").querySelectorAll(".seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.reserveTab = b.dataset.poolTab;
        $("reserveTabs").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        renderReserveDock();
      });
    });
    const dock = $("reserveDock");
    $("btnDockToggle").addEventListener("click", () => {
      const next = dock.dataset.mode === "expanded" ? "default" : "expanded";
      dock.dataset.mode = next;
      $("btnDockToggle").textContent = next === "expanded" ? "还原" : "展开";
      $("btnDockCollapse").textContent = "折叠";
    });
    $("btnDockCollapse").addEventListener("click", () => {
      const next = dock.dataset.mode === "collapsed" ? "default" : "collapsed";
      dock.dataset.mode = next;
      $("btnDockCollapse").textContent = next === "collapsed" ? "展开面板" : "折叠";
      $("btnDockToggle").textContent = "展开";
    });

    // Modals
    document.querySelectorAll("[data-close]").forEach((btn) => {
      btn.addEventListener("click", () => $(btn.dataset.close).classList.add("hidden"));
    });
    $("btnConfirmPromote").addEventListener("click", async () => {
      if (!state.promoteTargetId) return;
      try {
        await apiFetch("/api/hitl/promote-reserve", {
          method: "POST",
          body: JSON.stringify({
            project: state.currentProject,
            node_id: state.promoteTargetId,
            text: $("promoteText").value.trim(),
            priority: $("promotePriority").value,
          }),
        });
        $("promoteModal").classList.add("hidden");
        toast(`已将 ${state.promoteTargetId} 设为下一波探索方向`);
        await loadProjectState(state.currentProject);
        centerOnNode(state.promoteTargetId);
        selectNode(state.promoteTargetId);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnGlobalHitl").addEventListener("click", () => $("globalHitlModal").classList.remove("hidden"));
    $("btnConfirmGlobalHitl").addEventListener("click", async () => {
      const txt = $("globalHitlText").value.trim();
      if (!txt) { toast("请输入全局指导意见", "err"); return; }
      await submitNodeDirective("guide", "", txt, $("globalHitlPriority").value, $("globalHitlSticky").checked);
      $("globalHitlText").value = "";
      $("globalHitlModal").classList.add("hidden");
    });

    $("btnResolveAlert").addEventListener("click", async () => {
      const act = $("btnResolveAlert").dataset.action || "resolve_reframe";
      const note = prompt("可选：附带给下一波 Codex 的处理说明（可直接确定）", "人类专家已审阅并允许恢复自动推进。");
      if (note === null) return;
      await submitNodeDirective(act, "", note || "已人工核查放行", "high", false);
    });

    $("btnDocs").addEventListener("click", () => openDocsModal("mission"));
    $("docsTabs").querySelectorAll(".seg-btn").forEach((b) => {
      b.addEventListener("click", () => openDocsModal(b.dataset.doc));
    });

    $("btnSubmitToken").addEventListener("click", async () => {
      state.token = $("tokenInput").value.trim();
      localStorage.setItem("ccf_ar_token", state.token);
      $("tokenModal").classList.add("hidden");
      try {
        await loadProjects(true);
        toast("口令验证成功");
      } catch (err) {
        toast(err.message, "err");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    loadProjects(true).catch((err) => {
      toast(err.message, "err");
    });
  });
})();
