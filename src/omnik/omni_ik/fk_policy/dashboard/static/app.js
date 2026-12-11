"use strict";

(() => {
  const PALETTE = ["#087f8c", "#d28a35", "#7166b5", "#c36c85"];
  const STORAGE_KEY = "fk-policy-dashboard-v1";
  const MAX_RUNS = 4;
  const MAX_POINTS = 1000;
  const $ = (id) => document.getElementById(id);
  const state = {
    runs: new Map(), selected: [], focus: null, initialized: false,
    source: null, refreshing: false, xAxis: "control", smoothing: 0,
    showRaw: true, lastServerTime: null, lastSnapshotTime: null, noticeTimer: null,
  };
  const rewardLabels = {
    mean_reward: "总 Reward", mean_reward_dense: "Dense reward 合计",
    mean_reward_position_tier1: "位置 · Tier 1", mean_reward_position_tier2: "位置 · Tier 2",
    mean_reward_position_tier3: "位置 · Tier 3", mean_reward_orientation_tier1: "朝向 · Tier 1",
    mean_reward_orientation_tier2: "朝向 · Tier 2", mean_reward_orientation_tier3: "朝向 · Tier 3",
    mean_reward_velocity: "关节速度", mean_reward_acceleration: "关节加速度",
    mean_reward_default_pose: "默认姿态惩罚", mean_reward_collision: "碰撞惩罚",
    mean_reward_joint_limit: "关节限位惩罚", mean_reward_invalid_action: "无效动作惩罚",
    mean_reward_complete_path_bonus: "完整路径奖励",
    mean_reward_position: "位置 · 合计", mean_reward_orientation: "朝向 · 合计",
    mean_reward_reconstruction_error: "组成重构误差",
  };
  const rewardComponents = [
    "position_tier1", "position_tier2", "position_tier3", "orientation_tier1",
    "orientation_tier2", "orientation_tier3", "velocity", "acceleration", "default_pose",
    "collision", "joint_limit", "invalid_action", "complete_path_bonus",
  ].map((key) => `mean_reward_${key}`);
  const rewardDescriptions = {
    mean_reward_position_tier1: "位置跟踪 · 严格档",
    mean_reward_position_tier2: "位置跟踪 · 中间档",
    mean_reward_position_tier3: "位置跟踪 · 宽松档",
    mean_reward_orientation_tier1: "朝向跟踪 · 严格档",
    mean_reward_orientation_tier2: "朝向跟踪 · 中间档",
    mean_reward_orientation_tier3: "朝向跟踪 · 宽松档",
    mean_reward_velocity: "两帧关节差分对应的实际奖励",
    mean_reward_acceleration: "三帧关节二阶差分对应的实际奖励",
    mean_reward_default_pose: "逐关节偏离 default pose 的惩罚",
    mean_reward_collision: "碰撞产生的带符号贡献",
    mean_reward_joint_limit: "关节限位产生的带符号贡献",
    mean_reward_invalid_action: "无效动作产生的带符号贡献",
    mean_reward_complete_path_bonus: "轨迹终点的稀疏奖励 · 按窗口内全部 transition 平均",
  };

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = String(text);
    return node;
  }
  function number(value) {
    if (typeof value === "number") return Number.isFinite(value) ? value : null;
    if (typeof value === "string" && value.trim() !== "") {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? parsed : null;
    }
    return null;
  }
  function metric(row, key) { return row ? number(row[key]) : null; }
  function firstNumber(...values) {
    for (const value of values) {
      const parsed = number(value);
      if (parsed !== null) return parsed;
    }
    return null;
  }
  function format(value, digits = 3) {
    const parsed = number(value);
    if (parsed === null) return "—";
    if (parsed === 0) return "0";
    if (Math.abs(parsed) >= 1e7 || Math.abs(parsed) < Math.pow(10, -digits)) return parsed.toExponential(2);
    return parsed.toLocaleString("en-US", {maximumFractionDigits: digits});
  }
  function exact(value) {
    const parsed = number(value);
    return parsed === null ? "—" : parsed.toLocaleString("en-US", {maximumSignificantDigits: 8});
  }
  function rewardTick(value) {
    if (value === 0) return "0";
    return Math.abs(value) < 1e-3 || Math.abs(value) >= 1e5
      ? value.toExponential(1) : value.toLocaleString("en-US", {maximumSignificantDigits: 4});
  }
  function percent(value) {
    const parsed = number(value);
    return parsed === null ? "—" : `${format(parsed * 100, 2)}%`;
  }
  function timeString(value, includeDate = false) {
    if (value === undefined || value === null || value === "") return "—";
    const numeric = number(value);
    const date = new Date(numeric === null ? value : numeric * (numeric < 1e12 ? 1000 : 1));
    if (!Number.isFinite(date.getTime())) return "—";
    return date.toLocaleString("zh-CN", includeDate
      ? {month:"2-digit", day:"2-digit", hour:"2-digit", minute:"2-digit", second:"2-digit", hour12:false}
      : {hour:"2-digit", minute:"2-digit", second:"2-digit", hour12:false});
  }
  function bytes(value) {
    const parsed = number(value);
    if (parsed === null) return "—";
    return parsed >= 1073741824 ? `${format(parsed / 1073741824, 2)} GiB`
      : parsed >= 1048576 ? `${format(parsed / 1048576, 1)} MiB` : `${format(parsed, 0)} B`;
  }
  function trainConfig(run) {
    const config = run && run.config;
    return config && typeof config === "object" ? (config.config || config.train_config || config) : {};
  }
  function latest(run) {
    if (!run) return {};
    if (run.latest && typeof run.latest === "object") return run.latest;
    return Array.isArray(run.series) && run.series.length ? run.series[run.series.length - 1] : {};
  }
  function globalEnvs(run, row = latest(run)) {
    const config = trainConfig(run);
    const distributed = run && run.config && run.config.distributed || {};
    const direct = firstNumber(row.global_num_envs, run && run.global_num_envs,
      run && run.job_state && run.job_state.global_num_envs, distributed.global_num_envs);
    if (direct !== null && direct > 0) return direct;
    const perRank = firstNumber(config.num_envs, distributed.num_envs_per_rank,
      run && run.job_state && run.job_state.num_envs_per_gpu);
    const world = firstNumber(row.world_size, distributed.world_size, run && run.world_size,
      run && run.job_state && run.job_state.gpu_count);
    return perRank !== null && world !== null && perRank * world > 0 ? perRank * world : null;
  }
  function controlSteps(run, row = latest(run)) {
    const direct = metric(row, "control_steps");
    if (direct !== null) return direct;
    const count = globalEnvs(run, row), steps = metric(row, "steps");
    return count && steps !== null ? steps / count : steps === null ? firstNumber(run && run.control_steps) : null;
  }
  function replayKind(run) {
    const direct = trainConfig(run).replay_type || run.replay_type || run.job_state && run.job_state.variant;
    if (direct) return String(direct).toLowerCase();
    return /(^|[_-])dher([_-]|$)/i.test(run.name || run.id || "") ? "dher" : "standard";
  }
  function stageInfo(run) {
    const job = run && run.job_state || {};
    const stage = String(run && run.status || job.stage || "unknown");
    const map = {
      training: ["训练心跳更新中", "running"], running: ["近期有更新", "running"],
      stale: ["暂未更新", "pending"], preflight: ["初始化检查", "pending"],
      failed: ["失败", "failed"], stopped: ["已停止", "completed"],
      four_gpu_smoke: ["四卡预热", "running"],
      gpu_smoke_passed: ["预热通过", "running"], allocation_ready: ["初始化", "pending"],
      recovering: ["恢复中", "pending"], completed: ["已完成", "completed"],
      interrupted: ["已中断", "failed"], gpu_smoke_failed: ["预热失败", "failed"],
      failed_at_deadline: ["截止时退出", "failed"], failed_repeated_startup_errors: ["启动失败", "failed"],
      RUNNING: ["运行中", "running"], PENDING: ["排队中", "pending"],
      COMPLETED: ["已完成", "completed"], FAILED: ["失败", "failed"], CANCELLED: ["已取消", "failed"],
    };
    let info = map[stage] || [stage === "unknown" ? "状态未知" : stage, "unknown"];
    if (run && run.stale === true && !["completed","failed"].includes(info[1])) info = ["暂未更新", "pending"];
    return {label: info[0], kind: info[1], stage};
  }
  function selectedRuns() { return state.selected.map((id) => state.runs.get(id)).filter(Boolean); }
  function focusedRun() { return state.runs.get(state.focus) || selectedRuns()[0] || null; }
  function shortName(run) {
    const name = String(run.name || run.id);
    return name.replace(/^flashsac_t1_bimanual_home_/, "T1 · ").replace(/^flashsac_/, "");
  }
  function showNotice(message, temporary = false) {
    clearTimeout(state.noticeTimer);
    $("notice").textContent = message;
    $("notice").hidden = !message;
    if (message && temporary) state.noticeTimer = setTimeout(() => { $("notice").hidden = true; }, 6000);
  }
  function saveSelection() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify({selected:state.selected, focus:state.focus})); } catch (_) { /* Storage may be disabled. */ }
  }
  function experimentTime(run) {
    const created = firstNumber(run.created_unix_s, run.started_unix_s,
      run.job_state && run.job_state.started_unix_s);
    if (created !== null) return created;
    const stamp = String(run.name || run.id).match(/(?:^|[_-])(20\d{2})(\d{2})(\d{2})(?:[_-]|$)/);
    return stamp ? Date.UTC(Number(stamp[1]),Number(stamp[2])-1,Number(stamp[3])) / 1000 : number(run.updated_unix_s) || 0;
  }
  function chooseInitialRuns() {
    const runs = [...state.runs.values()].sort((a,b) => experimentTime(b)-experimentTime(a) || (number(b.updated_unix_s) || 0)-(number(a.updated_unix_s) || 0));
    let saved;
    try { saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null"); } catch (_) { saved = null; }
    if (saved && Array.isArray(saved.selected)) state.selected = [...new Set(saved.selected)].filter((id) => state.runs.has(id)).slice(0, MAX_RUNS);
    if (!state.selected.length) {
      const standard = runs.find((run) => replayKind(run) === "standard");
      const dher = runs.find((run) => replayKind(run) === "dher");
      state.selected = [standard, dher].filter(Boolean).map((run) => run.id);
      if (!state.selected.length && runs.length) state.selected = [runs[0].id];
    }
    state.focus = saved && state.selected.includes(saved.focus) ? saved.focus : state.selected[0] || null;
    state.initialized = true;
    connectEvents();
  }
  function mergeRun(run) {
    if (!run || typeof run !== "object" || !run.id) return;
    const old = state.runs.get(run.id) || {};
    state.runs.set(run.id, {...old, ...run});
  }
  function renderSidebar() {
    const list = $("run-list"), search = $("run-search").value.trim().toLowerCase();
    list.replaceChildren();
    $("run-count").textContent = String(state.runs.size);
    const runs = [...state.runs.values()].sort((a,b) => (number(b.updated_unix_s) || 0) - (number(a.updated_unix_s) || 0));
    for (const run of runs) {
      const jobId = run.job_state && run.job_state.job_id || run.job_id || "";
      if (search && !`${run.name || run.id} ${jobId}`.toLowerCase().includes(search)) continue;
      const isSelected = state.selected.includes(run.id);
      const row = element("div", `run-item${isSelected ? " selected" : ""}${run.id === state.focus ? " focused" : ""}`);
      const checkbox = element("input"); checkbox.type = "checkbox"; checkbox.checked = isSelected;
      checkbox.setAttribute("aria-label", `对比 ${run.name || run.id}`);
      checkbox.addEventListener("change", () => toggleRun(run.id, checkbox.checked));
      const info = element("div", "run-info");
      const name = element("button", "run-name", run.name || run.id); name.type = "button";
      name.title = run.path || run.name || run.id;
      name.addEventListener("click", () => {
        if (!state.selected.includes(run.id)) toggleRun(run.id, true);
        if (state.selected.includes(run.id)) { state.focus = run.id; saveSelection(); render(); }
      });
      const meta = element("div", "run-meta"), status = stageInfo(run), kind = replayKind(run);
      meta.title = "观测状态来自训练日志与心跳；并非 Slurm 实时作业查询。";
      meta.append(element("span", `status-dot ${status.kind}`), element("span", "", status.label), element("span", `run-kind ${kind === "dher" ? "dher" : ""}`, kind));
      if (jobId) meta.append(element("span", "", `#${jobId}`));
      info.append(name, meta); row.append(checkbox, info); list.append(row);
    }
    if (!list.childElementCount) list.append(element("p", "placeholder", state.runs.size ? "没有匹配的实验" : "还没有可读取的训练记录"));
  }
  function toggleRun(id, checked) {
    if (checked && !state.selected.includes(id)) {
      if (state.selected.length >= MAX_RUNS) { showNotice("最多同时对比 4 个实验，请先取消一个已选实验。", true); renderSidebar(); return; }
      state.selected.push(id);
      if (!state.focus) state.focus = id;
    } else if (!checked) {
      state.selected = state.selected.filter((item) => item !== id);
      if (state.focus === id) state.focus = state.selected[0] || null;
    }
    saveSelection(); connectEvents(); render();
  }
  function renderSelection() {
    const container = $("selected-runs"); container.replaceChildren();
    selectedRuns().forEach((run,index) => {
      const button = element("button", `run-chip${run.id === state.focus ? " focused" : ""}`); button.type = "button";
      button.title = run.name || run.id;
      const swatch = element("span", "swatch"); swatch.style.backgroundColor = PALETTE[index];
      button.append(swatch, element("span", "", shortName(run)));
      button.addEventListener("click", () => { state.focus = run.id; saveSelection(); render(); });
      container.append(button);
    });
    const empty = !state.selected.length;
    $("empty-state").hidden = !empty;
    $("dashboard-content").hidden = empty;
  }
  function checkpointList(run) {
    return Array.isArray(run && run.checkpoints) ? [...run.checkpoints].sort((a,b) => (number(b.steps) || 0) - (number(a.steps) || 0)) : [];
  }
  function renderSummary(run) {
    $("focus-name").textContent = run ? run.name || run.id : "等待实验数据";
    $("focus-path").textContent = run && run.path || "";
    const row = latest(run), cfg = trainConfig(run), job = run && run.job_state || {};
    const distributed = run && run.config && run.config.distributed || {};
    const envs = firstNumber(cfg.num_envs, job.num_envs_per_gpu, distributed.num_envs_per_rank);
    const world = firstNumber(row.world_size, job.gpu_count, distributed.world_size, run && run.world_size);
    const checkpoints = checkpointList(run), checkpoint = checkpoints[0] || run && run.latest_checkpoint || {};
    const capacity = firstNumber(cfg.replay_capacity, job.replay_capacity_per_gpu, distributed.replay_capacity_per_rank);
    let replay = metric(row, "replay_size_per_rank");
    if (replay === null && world) { const total = metric(row, "replay_size"); replay = total === null ? null : total / world; }
    const position = metric(row, "mean_max_hand_position_error_m"), angle = orientationMetric(row);
    const status = stageInfo(run);
    const cards = [
      ["Global transitions", format(row.steps,0), `${format(controlSteps(run,row),0)} 控制步`],
      ["并行环境 / GPU", format(envs,0), `${format(world,0)} 卡 · 总计 ${format(globalEnvs(run,row),0)} 环境`],
      ["Replay / GPU", format(replay,0), `容量 ${format(capacity,0)} · ${run ? replayKind(run) : "—"}`],
      ["最近 checkpoint", format(checkpoint.steps,0), timeString(checkpoint.created_unix_s || checkpoint.created_utc || checkpoint.updated_unix_s,true)],
      ["末端误差 · m / °", `${format(position,3)} / ${format(angle,2)}`, `α ${format(row.temperature,5)} · 成功率 ${percent(row.whole_path_success_rate)}`],
      ["训练观测状态", status.label, `记录 Job ${job.job_id || run && run.job_id || "—"} · ${timeString(run && run.updated_unix_s)}`, "job"],
    ];
    const container = $("summary-cards"); container.replaceChildren();
    for (const [title,value,secondary,extra] of cards) {
      const card = element("div", `stat-card ${extra || ""}`);
      card.append(element("p", "stat-title", title), element("div", "stat-value", value), element("p", "stat-secondary", secondary));
      container.append(card);
    }
  }
  function availableRewardKeys() {
    const keys = new Set(["mean_reward", "mean_reward_dense", ...rewardComponents]);
    selectedRuns().forEach((run) => {
      for (const key of Object.keys(latest(run))) if (key.startsWith("mean_reward_") && key !== "mean_reward_reconstruction_error") keys.add(key);
    });
    return [...keys];
  }
  function updateRewardSelect() {
    const select = $("reward-metric"), value = select.value || "mean_reward";
    const keys = availableRewardKeys();
    if (select.options.length === keys.length && [...select.options].every((option,index) => option.value === keys[index])) return;
    select.replaceChildren();
    keys.forEach((key) => { const option = element("option", "", rewardLabels[key] || key); option.value = key; select.append(option); });
    select.value = keys.includes(value) ? value : "mean_reward";
  }
  function renderDetails(run) {
    const row = latest(run), body = $("reward-table"); body.replaceChildren();
    const keys = [...rewardComponents];
    ["position", "orientation"].forEach((kind) => {
      const key = `mean_reward_${kind}`;
      const hasTiers = [1,2,3].every((tier) => metric(row,`${key}_tier${tier}`) !== null);
      if (!hasTiers && metric(row,key) !== null) keys.unshift(key);
    });
    keys.forEach((key) => {
      const tr = element("tr"); tr.append(element("td", "", rewardLabels[key] || key), element("td", "number", exact(row[key])), element("td", "metric-key", key));
      body.append(tr);
    });
    $("reward-reconstruction").textContent = metric(row,"mean_reward_reconstruction_error") === null ? "" : `重构误差 ${format(row.mean_reward_reconstruction_error,6)}`;
    const checkpoints = checkpointList(run), table = $("checkpoint-table"); table.replaceChildren();
    $("checkpoint-count").textContent = String(checkpoints.length);
    checkpoints.forEach((checkpoint) => {
      const tr = element("tr"); tr.title = checkpoint.path || "";
      tr.append(element("td", "", format(checkpoint.steps,0)), element("td", "", timeString(checkpoint.created_unix_s || checkpoint.created_utc,true)), element("td", "", bytes(checkpoint.size_bytes)));
      table.append(tr);
    });
    if (!checkpoints.length) { const tr=element("tr"), td=element("td", "empty-cell", "暂无已发布 checkpoint"); td.colSpan=3; tr.append(td); table.append(tr); }
    $("config-json").textContent = run && run.config ? JSON.stringify(run.config,null,2) : "暂无配置；旧实验可能未保存 resolved_config.json。";
    const logs = run && (run.log_tail || run.latest_logs || run.logs);
    $("log-preview").textContent = logs ? (Array.isArray(logs) ? logs.join("\n") : typeof logs === "string" ? logs : JSON.stringify(logs,null,2)) : JSON.stringify(row,null,2);
    const count = run && number(run.metrics_count);
    const points = run && Array.isArray(run.series) ? run.series.length : 0;
    $("data-description").textContent = count === null
      ? `服务端最多返回 ${MAX_POINTS.toLocaleString()} 个历史点；缺失指标留空。`
      : `当前详情：${format(count,0)} 条日志，展示 ${format(points,0)} 个历史点。时间轴在恢复训练后累计计时。`;
  }
  function orientationMetric(row) {
    const degrees = metric(row,"mean_max_hand_orientation_error_deg");
    if (degrees !== null) return degrees;
    const radians = metric(row,"mean_max_hand_orientation_error_rad");
    return radians === null ? null : radians * 180 / Math.PI;
  }
  function plotDefinition(name) {
    const standard = (key,unit="",isPercent=false) => ({key,unit,isPercent,get:(row) => metric(row,key)});
    if (rewardComponents.includes(name)) return standard(name, "reward");
    switch (name) {
      case "reward": return standard($("reward-metric").value || "mean_reward", "reward");
      case "position": return standard("mean_max_hand_position_error_m", "m");
      case "orientation": return {key:"mean_max_hand_orientation_error_rad",unit:"°",get:orientationMetric};
      case "temperature": return standard("temperature", "α");
      case "actor": return standard("actor_loss", "loss");
      case "critic": return standard("critic_loss", "loss");
      case "speed": {
        const key = $("speed-metric").value;
        return {key,unit:key === "window_transitions_per_s" ? "transitions/s" : "s",get:(row) => key === "window_transitions_per_s" ? firstNumber(row.window_transitions_per_s,row.transitions_per_s) : metric(row,key)};
      }
      case "success": return standard($("success-metric").value, "%", true);
      case "dher": return standard($("dher-metric").value, "%", true);
      default: return standard("mean_reward");
    }
  }

  function mountRewardCharts() {
    const grid = $("reward-component-charts");
    for (const key of rewardComponents) {
      const panel = element("article", `panel chart-panel reward-component${key === "mean_reward_complete_path_bonus" ? " reward-completion" : ""}`);
      panel.dataset.rewardMetric = key;
      const header = element("div", "panel-header"), title = element("div");
      title.append(element("h2", "", rewardLabels[key]), element("p", "", rewardDescriptions[key]));
      const value = element("span", "reward-latest", "未记录");
      value.dataset.rewardLatest = key;
      value.title = "当前详情实验 · 最新原始值";
      const chart = element("div", "chart"); chart.dataset.chart = key;
      header.append(title, value);
      panel.append(header, chart);
      const field = element("p", "reward-field", key); field.title = key;
      panel.append(field); grid.append(panel);
    }
  }
  function renderRewardValues(run) {
    const row = latest(run);
    document.querySelectorAll("[data-reward-latest]").forEach((label) => {
      const value = metric(row, label.dataset.rewardLatest);
      label.textContent = value === null ? "未记录" : exact(value);
      label.classList.toggle("missing", value === null);
    });
  }
  function xLabel() { return state.xAxis === "control" ? "控制步" : state.xAxis === "transitions" ? "Global transitions" : "累计训练时间 · min"; }
  function chartPoints(run, definition) {
    if (!Array.isArray(run.series)) return [];
    let lastElapsed = null, elapsedOffset = 0, ema = null;
    const points = [];
    for (const row of run.series) {
      if (!row || typeof row !== "object") continue;
      const elapsed = metric(row,"elapsed_s");
      if (elapsed !== null) {
        if (lastElapsed !== null && elapsed < lastElapsed) elapsedOffset += lastElapsed;
        lastElapsed = elapsed;
      }
      const x = state.xAxis === "control" ? controlSteps(run,row) : state.xAxis === "transitions" ? metric(row,"steps") : elapsed === null ? null : (elapsedOffset + elapsed) / 60;
      if (x === null || !Number.isFinite(x)) continue;
      const raw = definition.get(row);
      if (raw !== null) ema = ema === null ? raw : state.smoothing * ema + (1-state.smoothing) * raw;
      points.push({x, raw, y:raw === null ? null : state.smoothing ? ema : raw});
    }
    return points;
  }

  class LineChart {
    constructor(container, name) {
      this.container=container; this.name=name; this.canvas=element("canvas");
      this.canvas.setAttribute("role","img"); this.canvas.setAttribute("aria-label", container.parentElement.querySelector("h2").textContent);
      this.empty=element("div","chart-empty","等待指标数据");
      this.tooltip=element("div","chart-tooltip"); this.tooltip.hidden=true;
      this.legend=element("div","chart-legend");
      container.append(this.canvas,this.empty,this.tooltip); container.after(this.legend);
      this.pointer=null; this.layout=null; this.series=[];
      this.canvas.addEventListener("pointermove",(event) => {
        const bounds=this.canvas.getBoundingClientRect(); this.pointer={x:event.clientX-bounds.left,y:event.clientY-bounds.top}; this.draw(); this.showTooltip();
      });
      this.canvas.addEventListener("pointerleave",() => { this.pointer=null; this.tooltip.hidden=true; this.draw(); });
      this.observer=new ResizeObserver(() => this.draw()); this.observer.observe(container);
    }
    update() {
      this.definition=plotDefinition(this.name);
      this.series=selectedRuns().map((run,index) => ({run,color:PALETTE[index],points:chartPoints(run,this.definition)}));
      this.legend.replaceChildren();
      for (const item of this.series) {
        const legend=element("span","legend-item"),swatch=element("span","swatch"),label=element("span","legend-label",shortName(item.run));
        swatch.style.backgroundColor=item.color; label.title=item.run.name || item.run.id;
        if (!item.points.some((point) => point.raw !== null)) label.textContent += " · 暂无指标";
        legend.append(swatch,label);this.legend.append(legend);
      }
      this.draw(); if (this.pointer) this.showTooltip();
    }
    draw() {
      const width=this.container.clientWidth-17,height=this.container.clientHeight;
      if (width < 80 || height < 80) return;
      const ratio=Math.min(window.devicePixelRatio || 1,3);
      if (this.canvas.width!==Math.round(width*ratio) || this.canvas.height!==Math.round(height*ratio)) { this.canvas.width=Math.round(width*ratio);this.canvas.height=Math.round(height*ratio); }
      this.canvas.style.width=`${width}px`;this.canvas.style.height=`${height}px`;
      const ctx=this.canvas.getContext("2d"); if (!ctx) return;
      ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,width,height);
      const valid=this.series.flatMap((item) => item.points.filter((point) => point.raw!==null));
      this.empty.hidden=valid.length>0;
      const left=65,right=18,top=23,bottom=43,plotWidth=width-left-right,plotHeight=height-top-bottom;
      let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
      for (const point of valid) { xmin=Math.min(xmin,point.x);xmax=Math.max(xmax,point.x);ymin=Math.min(ymin,point.y, state.showRaw ? point.raw : point.y);ymax=Math.max(ymax,point.y,state.showRaw ? point.raw : point.y); }
      if (!valid.length) { xmin=0;xmax=1;ymin=0;ymax=1; }
      if (xmin===xmax) { const pad=Math.abs(xmin)*.05 || 1;xmin-=pad;xmax+=pad; }
      if (this.definition && this.definition.isPercent) { ymin=Math.min(0,ymin);ymax=Math.max(1,ymax); }
      else { const pad=(ymax-ymin)*.12 || Math.abs(ymin)*.12 || .1;ymin-=pad;ymax+=pad; }
      const sx=(x) => left+(x-xmin)/(xmax-xmin)*plotWidth,sy=(y) => top+plotHeight-(y-ymin)/(ymax-ymin)*plotHeight;
      this.layout={width,height,left,right,top,bottom,plotWidth,plotHeight,xmin,xmax,ymin,ymax,sx,sy};
      ctx.font="10px -apple-system, BlinkMacSystemFont, sans-serif";ctx.lineWidth=1;ctx.fillStyle="#94a0b1";ctx.textAlign="right";ctx.textBaseline="middle";
      for (let i=0;i<=4;i++) {
        const y=top+plotHeight*i/4,value=ymax-(ymax-ymin)*i/4;
        ctx.strokeStyle="#edf1f5";ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(width-right,y);ctx.stroke();
        const label = this.definition && this.definition.isPercent ? `${format(value*100,1)}%`
          : this.definition && rewardComponents.includes(this.definition.key) ? rewardTick(value) : format(value,3);
        ctx.fillText(label,left-10,y);
      }
      if (this.definition && rewardComponents.includes(this.definition.key) && ymin <= 0 && ymax >= 0) {
        ctx.strokeStyle="#b6c2cf";ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(left,sy(0));ctx.lineTo(width-right,sy(0));ctx.stroke();ctx.setLineDash([]);
      }
      ctx.textAlign="center";ctx.textBaseline="top";
      for (let i=0;i<=4;i++) { const x=left+plotWidth*i/4,value=xmin+(xmax-xmin)*i/4;ctx.fillText(format(value,state.xAxis==="elapsed"?1:0),x,height-bottom+11); }
      ctx.fillStyle="#a5aebc";ctx.font="9px -apple-system, BlinkMacSystemFont, sans-serif";ctx.textAlign="right";ctx.fillText(xLabel(),width-right,height-13);
      ctx.textAlign="left";ctx.fillText(this.definition && this.definition.unit || "",left,6);
      ctx.save();ctx.beginPath();ctx.rect(left,top,plotWidth,plotHeight);ctx.clip();
      for (const item of this.series) {
        const drawLine=(field,alpha,lineWidth) => {
          ctx.strokeStyle=item.color;ctx.globalAlpha=alpha;ctx.lineWidth=lineWidth;ctx.lineJoin="round";ctx.beginPath();let active=false;
          for (const point of item.points) { const y=point[field];if (y===null || !Number.isFinite(y)) { active=false;continue; } const x=sx(point.x),cy=sy(y);if (!active)ctx.moveTo(x,cy);else ctx.lineTo(x,cy);active=true; }
          ctx.stroke();
        };
        if (state.smoothing && state.showRaw) drawLine("raw",.2,1);
        drawLine("y",1,1.8);ctx.globalAlpha=1;
        const finite=item.points.filter((point) => point.y!==null);
        if (finite.length===1) { ctx.fillStyle=item.color;ctx.beginPath();ctx.arc(sx(finite[0].x),sy(finite[0].y),2.5,0,Math.PI*2);ctx.fill(); }
      }
      if (this.pointer && valid.length && this.pointer.x>=left && this.pointer.x<=width-right) {
        ctx.strokeStyle="#bac5d2";ctx.lineWidth=1;ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(this.pointer.x,top);ctx.lineTo(this.pointer.x,height-bottom);ctx.stroke();ctx.setLineDash([]);
      }
      ctx.restore();
    }
    showTooltip() {
      const layout=this.layout;
      if (!layout || !this.pointer || this.pointer.x<layout.left || this.pointer.x>layout.width-layout.right || this.pointer.y<layout.top || this.pointer.y>layout.height-layout.bottom) { this.tooltip.hidden=true;return; }
      const target=layout.xmin+(this.pointer.x-layout.left)/layout.plotWidth*(layout.xmax-layout.xmin);
      this.tooltip.replaceChildren();this.tooltip.append(element("div","tooltip-heading",`${xLabel()} ${format(target,state.xAxis==="elapsed"?2:0)} · 原始值`));
      let count=0;
      for (const item of this.series) {
        let nearest=null,distance=Infinity;
        for (const point of item.points) { if (point.raw===null)continue;const difference=Math.abs(point.x-target);if (difference<distance) { distance=difference;nearest=point; } }
        if (!nearest)continue;
        const row=element("div","tooltip-row"),swatch=element("span","swatch"),name=element("span","name",shortName(item.run));swatch.style.backgroundColor=item.color;
        name.title=item.run.name || item.run.id;
        const value=this.definition.isPercent?percent(nearest.raw):exact(nearest.raw);
        row.append(swatch,name,element("span","value",value));this.tooltip.append(row);
        this.tooltip.append(element("div","subtle",`样本 ${format(nearest.x,state.xAxis==="elapsed"?2:0)}${state.smoothing ? ` · EMA ${this.definition.isPercent?percent(nearest.y):exact(nearest.y)}` : ""}`));count++;
      }
      this.tooltip.hidden=!count;
      const maxLeft=Math.max(8,layout.width-this.tooltip.offsetWidth-5),maxTop=Math.max(5,layout.height-this.tooltip.offsetHeight-6);
      this.tooltip.style.left=`${Math.min(Math.max(8,this.pointer.x+18),maxLeft)}px`;
      this.tooltip.style.top=`${Math.min(Math.max(6,this.pointer.y-20),maxTop)}px`;
    }
  }

  mountRewardCharts();
  const charts=[...document.querySelectorAll("[data-chart]")].map((container) => new LineChart(container,container.dataset.chart));
  function render() {
    renderSidebar();renderSelection();renderSummary(focusedRun());updateRewardSelect();renderDetails(focusedRun());
    renderRewardValues(focusedRun());
    charts.forEach((chart) => chart.update());
    if (state.lastSnapshotTime !== null) $("last-updated").textContent=`数据更新 ${timeString(state.lastSnapshotTime)}`;
  }
  function connection(kind,text) {
    $("connection-badge").className=`badge ${kind}`;$("connection-text").textContent=text;
  }
  function connectEvents() {
    if (state.source) { state.source.close();state.source=null; }
    if (!state.selected.length) { connection("pending","未选择实验");return; }
    const query=new URLSearchParams({runs:state.selected.join(","),max_points:String(MAX_POINTS)});
    const source=new EventSource(`/api/events?${query}`);state.source=source;connection("pending","连接中");
    source.onopen=() => { if (state.source===source)connection("connected","实时连接"); };
    source.onerror=() => { if (state.source===source)connection("disconnected","断线 · 自动重连"); };
    source.addEventListener("snapshot",(event) => {
      if (state.source!==source)return;
      try {
        const payload=JSON.parse(event.data);
        if (!Array.isArray(payload.runs))throw new Error("服务返回的实验数据格式不正确");
        payload.runs.forEach(mergeRun);state.lastServerTime=number(payload.server_time) || Date.now()/1000;
        state.lastSnapshotTime=state.lastServerTime;
        connection("connected","实时连接");render();
      } catch (error) { showNotice(`快照解析失败：${error.message}`); }
    });
  }
  async function refreshExperiments(manual=false) {
    if (state.refreshing)return;
    state.refreshing=true;$("refresh-button").disabled=true;
    const controller=new AbortController(),timeout=setTimeout(() => controller.abort(),15000);
    try {
      const response=await fetch("/api/experiments",{cache:"no-store",signal:controller.signal});
      if (!response.ok)throw new Error(`HTTP ${response.status}`);
      const payload=await response.json();if (!Array.isArray(payload.runs))throw new Error("实验列表格式不正确");
      payload.runs.forEach(mergeRun);state.lastServerTime=number(payload.server_time) || Date.now()/1000;
      if (!state.initialized)chooseInitialRuns();
      $("list-updated").textContent=`列表 ${timeString(payload.server_time)}`;
      if (manual)showNotice("实验列表已更新。历史曲线由实时连接持续推送。",true);
      render();
    } catch (error) {
      showNotice(error.name==="AbortError"?"读取实验列表超时；将自动重试。":"无法读取实验列表："+error.message);
      if (!state.initialized)connection("disconnected","等待服务");
    } finally { clearTimeout(timeout);state.refreshing=false;$("refresh-button").disabled=false; }
  }
  $("run-search").addEventListener("input",renderSidebar);
  $("refresh-button").addEventListener("click",() => refreshExperiments(true));
  $("x-axis").addEventListener("change",(event) => { state.xAxis=event.target.value;charts.forEach((chart) => chart.update()); });
  $("smoothing").addEventListener("change",(event) => { state.smoothing=Number(event.target.value);charts.forEach((chart) => chart.update()); });
  $("show-raw").addEventListener("change",(event) => { state.showRaw=event.target.checked;charts.forEach((chart) => chart.update()); });
  ["reward-metric","speed-metric","success-metric","dher-metric"].forEach((id) => $(id).addEventListener("change",() => charts.forEach((chart) => chart.update())));
  document.addEventListener("visibilitychange",() => { if (!document.hidden)refreshExperiments(); });
  window.addEventListener("pagehide",() => { if (state.source)state.source.close(); });
  window.addEventListener("pageshow",(event) => { if (event.persisted && state.initialized)connectEvents(); });
  $("timezone").textContent=Intl.DateTimeFormat().resolvedOptions().timeZone || "本地时间";
  refreshExperiments();setInterval(refreshExperiments,30000);
})();
