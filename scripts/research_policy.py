"""Shared routing for user-selected policies. JSON is a safe subset of YAML."""
import json
import math
from pathlib import Path

MODES = ("conservative", "aggressive")
NEW_VERDICTS = ("EXPLORE", "INCUBATE")
CLOSED_NODE_STATUSES = (
    "pruned",
    "pivoted",
    "parked",
    "evicted_from_reserve",
    "crash",
    "reframe_alert",
)
DEFAULT_SCHEDULING = {
    "max_active_focus": 3,
    "max_wait_waves": 2,
    "incubation_trials": 3,
    "reserve_capacity": 8,
    "max_auto_revisits": 1,
    "explore_gpu_reserve": "auto",
    "new_family_cadence": 4,
    "pareto_protection": True,
    "batch_fill_gpus": True,
}


def load_policy(mode):
    if mode not in MODES:
        raise ValueError("Explicit research mode required")
    p = Path(__file__).resolve().parents[1] / "policies" / (mode + ".yaml")
    policy = json.loads(p.read_text(encoding="utf-8"))
    if policy["mode"] != mode:
        raise ValueError("Wrong research policy")
    return policy


def _is_unset_scalar(val):
    if val is None or isinstance(val, list) and not val:
        return True
    s = str(val).strip().lower()
    return s in ("", "null", "none", "~")


def _parse_bool_flag(val, default):
    if isinstance(val, bool):
        return val
    if _is_unset_scalar(val):
        return default
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "y", "on"):
        return True
    if s in ("false", "0", "no", "n", "off"):
        return False
    return default


def _parse_pos_int(val, default):
    if isinstance(val, bool):
        return default
    if _is_unset_scalar(val):
        return default
    try:
        iv = int(str(val).strip())
        return iv if iv >= 1 else default
    except Exception:
        return default


def resolve_explore_gpu_reserve(raw_value, max_gpus):
    """Resolve effective GPU reserve for new-family exploration without starving focus jobs."""
    try:
        cap = int(max_gpus or 0)
    except Exception:
        cap = 0
    if cap <= 1:
        return 0
    if _is_unset_scalar(raw_value) or str(raw_value).strip().lower() == "auto":
        return 2 if cap >= 4 else 1
    try:
        val = int(str(raw_value).strip())
    except Exception:
        return 2 if cap >= 4 else 1
    return max(0, min(val, cap - 1))


def resolve_scheduling_config(spec=None, daemon_args=None, meta=None):
    """Resolve governance defaults <- policy YAML <- spec.json <- mission meta <- CLI overrides."""
    spec = spec or {}
    meta = meta or {}
    cfg = dict(DEFAULT_SCHEDULING)

    mode = (
        getattr(daemon_args, "research_mode", None)
        or meta.get("research_mode")
        or spec.get("research_mode")
    )
    if mode in MODES:
        try:
            pol = load_policy(mode)
            if isinstance(pol.get("scheduling"), dict):
                cfg.update(pol["scheduling"])
            if "incubation_trials" in pol and "incubation_trials" not in (pol.get("scheduling") or {}):
                cfg["incubation_trials"] = int(pol["incubation_trials"])
        except Exception:
            pass

    if isinstance(spec.get("scheduling"), dict):
        for k, v in spec["scheduling"].items():
            if k in cfg and not _is_unset_scalar(v):
                cfg[k] = v

    int_keys = (
        "max_active_focus",
        "max_wait_waves",
        "incubation_trials",
        "reserve_capacity",
        "max_auto_revisits",
        "new_family_cadence",
    )
    bool_keys = ("pareto_protection", "batch_fill_gpus")

    for k in int_keys:
        if k in meta and not _is_unset_scalar(meta.get(k)):
            cfg[k] = _parse_pos_int(meta.get(k), cfg[k])
    for k in bool_keys:
        if k in meta and not _is_unset_scalar(meta.get(k)):
            cfg[k] = _parse_bool_flag(meta.get(k), cfg[k])
    if "explore_gpu_reserve" in meta and not _is_unset_scalar(meta.get("explore_gpu_reserve")):
        raw_res = str(meta.get("explore_gpu_reserve")).strip()
        if raw_res.lower() == "auto":
            cfg["explore_gpu_reserve"] = "auto"
        else:
            try:
                cfg["explore_gpu_reserve"] = max(0, int(raw_res))
            except Exception:
                pass

    if daemon_args is not None:
        cli_map = (
            ("max_active_focus", "max_active_focus"),
            ("max_wait_waves", "max_wait_waves"),
            ("reserve_capacity", "reserve_capacity"),
            ("new_family_cadence", "new_family_cadence"),
        )
        for attr, key in cli_map:
            val = getattr(daemon_args, attr, None)
            if val is not None:
                cfg[key] = max(1, int(val))
        raw_cli_res = getattr(daemon_args, "explore_gpu_reserve", None)
        if raw_cli_res is not None and str(raw_cli_res).strip() != "":
            s_res = str(raw_cli_res).strip()
            if s_res.lower() == "auto":
                cfg["explore_gpu_reserve"] = "auto"
            else:
                try:
                    cfg["explore_gpu_reserve"] = max(0, int(s_res))
                except Exception:
                    pass
        if bool(getattr(daemon_args, "no_pareto_protection", False)):
            cfg["pareto_protection"] = False
        if bool(getattr(daemon_args, "no_batch_fill", False)):
            cfg["batch_fill_gpus"] = False

    for k in int_keys:
        cfg[k] = _parse_pos_int(cfg.get(k), DEFAULT_SCHEDULING[k])
    for k in bool_keys:
        cfg[k] = _parse_bool_flag(cfg.get(k), DEFAULT_SCHEDULING[k])

    raw_gpus = None
    if daemon_args is not None and getattr(daemon_args, "max_gpus", None) is not None:
        raw_gpus = getattr(daemon_args, "max_gpus")
    elif not _is_unset_scalar(meta.get("max_gpus")):
        raw_gpus = meta.get("max_gpus")
    elif not _is_unset_scalar(spec.get("max_gpus")):
        raw_gpus = spec.get("max_gpus")
    try:
        max_gpus = int(raw_gpus) if raw_gpus is not None else 0
    except Exception:
        max_gpus = 0

    eff_reserve = resolve_explore_gpu_reserve(cfg.get("explore_gpu_reserve"), max_gpus)
    cfg["explore_gpu_reserve_effective"] = eff_reserve
    return cfg


def validate_scheduling_meta(meta, max_gpus=None):
    """Validate optional Mission Charter frontmatter scheduling governance fields."""
    errors = []
    meta = meta or {}
    pos_int_fields = (
        ("max_active_focus", "在研谱系上限"),
        ("max_wait_waves", "防饿死最大等待波次"),
        ("incubation_trials", "单谱系最大孵化实验次数"),
        ("reserve_capacity", "候选池容量上限"),
        ("max_auto_revisits", "候选池自动复审上限"),
        ("new_family_cadence", "新机制家族探索保底周期"),
    )
    for field, label in pos_int_fields:
        if field not in meta or _is_unset_scalar(meta.get(field)):
            continue
        raw = meta.get(field)
        try:
            iv = int(str(raw).strip())
            if isinstance(raw, bool) or iv < 1:
                raise ValueError("must be >= 1")
        except Exception:
            errors.append((
                "frontmatter.{}".format(field),
                "`{}` ({}) 取值无效 (`{}`) ，必须为 >= 1 的正整数。".format(field, label, raw),
                "建议设为默认值 `{}`。".format(DEFAULT_SCHEDULING[field]),
            ))

    if "explore_gpu_reserve" in meta and not _is_unset_scalar(meta.get("explore_gpu_reserve")):
        raw_res = str(meta.get("explore_gpu_reserve")).strip()
        if raw_res.lower() != "auto":
            try:
                rv = int(raw_res)
                if rv < 0:
                    raise ValueError("negative")
                if max_gpus is not None and int(max_gpus) > 0 and rv >= int(max_gpus):
                    errors.append((
                        "frontmatter.explore_gpu_reserve",
                        "`explore_gpu_reserve` (`{}`) 必须小于 `max_gpus` (`{}`)，否则重点方向将无卡可用。".format(rv, max_gpus),
                        "建议设为 `auto`（4 卡以上自动留 2 卡、2-3 卡留 1 卡、单卡留 0 卡），或设为小于 `{}` 的非负整数。".format(max_gpus),
                    ))
            except ValueError:
                errors.append((
                    "frontmatter.explore_gpu_reserve",
                    "`explore_gpu_reserve` 取值无效 (`{}`)。".format(raw_res),
                    "应设为 `auto` 或小于 `max_gpus` 的非负整数。",
                ))

    for bfield in ("pareto_protection", "batch_fill_gpus"):
        if bfield not in meta or _is_unset_scalar(meta.get(bfield)):
            continue
        raw_b = meta.get(bfield)
        if not isinstance(raw_b, bool) and str(raw_b).strip().lower() not in (
            "true", "false", "1", "0", "yes", "no", "y", "n", "on", "off"
        ):
            errors.append((
                "frontmatter.{}".format(bfield),
                "`{}` 取值无效 (`{}`)，必须为布尔值 `true` 或 `false`。".format(bfield, raw_b),
                "建议保持默认值 `true`。",
            ))
    return errors


def analyze_scheduling_state(tree, spec, wave, max_gpus=1, sched_cfg=None):
    """Compute WIP cap, P0 starvation aging, exploration cadence, and GPU slot budgets."""
    tree = tree or {}
    spec = spec or {}
    nodes = tree.get("nodes", {}) or {}
    reviews = tree.get("reviews", []) or []
    cfg = dict(sched_cfg) if sched_cfg is not None else resolve_scheduling_config(spec)
    cur_wave = int(wave or 0)
    cap = int(max_gpus or 0)

    latest_review_wave = {}
    for r in reviews:
        nid = r.get("node_id")
        verdict = str(r.get("verdict") or "").upper()
        try:
            rw = int(r.get("wave") or 0)
        except Exception:
            rw = 0
        if nid and verdict in ("INCUBATE", "DEEPEN") and rw > 0:
            if rw > latest_review_wave.get(nid, 0):
                latest_review_wave[nid] = rw

    closed = set(CLOSED_NODE_STATUSES)
    lineages_by_root = {}
    for nid, n in nodes.items():
        if n.get("is_baseline"):
            continue
        if str(n.get("status") or "") in closed:
            continue
        verdict = str(n.get("critic_verdict") or "").upper()
        if verdict == "INCUBATE":
            root = n.get("incubation_root") or nid
            root_node = nodes.get(root, {})
            if not root_node or str(root_node.get("status") or "") in closed:
                continue
            trials_used = sum(1 for x in nodes.values() if x.get("incubation_root") == root)
            if trials_used >= int(cfg["incubation_trials"]):
                continue
            existing = lineages_by_root.get(root)
            if existing is None or existing["verdict"] != "DEEPEN":
                lineages_by_root[root] = {
                    "root": root,
                    "verdict": "INCUBATE",
                    "trials_used": trials_used,
                    "incubation_trials": int(cfg["incubation_trials"]),
                }
        elif verdict == "DEEPEN":
            stage = str(n.get("stage") or "A").upper()
            if stage == "A":
                done_b = any(
                    (
                        x.get("supporting_stage_a_node") == nid
                        or (x.get("parent_id") == nid and str(x.get("stage") or "").upper() == "B")
                    )
                    and str(x.get("status") or "") in ("completed", "keep", "milestone")
                    for x in nodes.values()
                )
            else:
                done_b = any(
                    x.get("parent_id") == nid
                    and not x.get("is_baseline")
                    and str(x.get("status") or "") in ("completed", "keep", "milestone")
                    for x in nodes.values()
                )
            if done_b:
                continue
            lineages_by_root[nid] = {
                "root": nid,
                "verdict": "DEEPEN",
                "trials_used": 0,
                "incubation_trials": int(cfg["incubation_trials"]),
            }

    active_focus_lineages = []
    for root, item in lineages_by_root.items():
        rnode = nodes.get(root, {})
        try:
            approved_wave = int(rnode.get("approved_wave") or latest_review_wave.get(root, 0) or 0)
        except Exception:
            approved_wave = int(latest_review_wave.get(root, 0) or 0)
        has_followup = False
        for cid, child in nodes.items():
            if cid == root:
                continue
            if (
                child.get("parent_id") == root
                or child.get("incubation_root") == root
                or child.get("supporting_stage_a_node") == root
            ):
                try:
                    cwave = int(child.get("registered_wave") or 0)
                except Exception:
                    cwave = 0
                if (approved_wave > 0 and cwave > approved_wave) or str(child.get("status") or "") in ("pending", "revisiting"):
                    has_followup = True
                    break
        wait_waves = max(0, cur_wave - approved_wave) if (approved_wave > 0 and not has_followup) else 0
        is_starved = wait_waves >= int(cfg["max_wait_waves"])
        entry = dict(
            item,
            approved_wave=approved_wave,
            wait_waves=wait_waves,
            starved_p0=is_starved,
            has_followup=has_followup,
        )
        active_focus_lineages.append(entry)

    active_focus_lineages.sort(key=lambda x: (-int(x["starved_p0"]), -int(x["wait_waves"]), x["root"]))
    starved_p0 = [x["root"] for x in active_focus_lineages if x["starved_p0"]]

    activity_waves = set()
    for r in reviews:
        try:
            rw = int(r.get("wave") or 0)
        except Exception:
            rw = 0
        if 0 < rw < cur_wave:
            activity_waves.add(rw)
    for n in nodes.values():
        try:
            reg_w = int(n.get("registered_wave") or 0)
        except Exception:
            reg_w = 0
        if 0 < reg_w < cur_wave:
            activity_waves.add(reg_w)
        se = n.get("stage_e") or {}
        if isinstance(se, dict):
            try:
                se_w = int(se.get("wave") or 0)
            except Exception:
                se_w = 0
            if 0 < se_w < cur_wave:
                activity_waves.add(se_w)

    stage_a_registered = []
    for nid, n in nodes.items():
        if n.get("is_baseline") or str(n.get("stage") or "A").upper() != "A":
            continue
        try:
            reg_w = int(n.get("registered_wave") or 0)
        except Exception:
            reg_w = 0
        if 0 < reg_w < cur_wave:
            stage_a_registered.append((reg_w, nid, n))
    stage_a_registered.sort(key=lambda t: (t[0], t[1]))

    seen_families = set()
    last_new_family_wave = 0
    for reg_w, _, n in stage_a_registered:
        fam = str(n.get("method_family") or "").strip()
        track = str(n.get("exploration_track") or "").strip()
        pid = n.get("parent_id")
        is_fresh = (
            track == "new_mechanism"
            or (bool(fam) and fam not in seen_families)
            or (
                not fam
                and pid in (None, "", "baseline_stage_a")
                and track not in ("incubation", "cross_branch", "refutation")
            )
        )
        if fam:
            seen_families.add(fam)
        if is_fresh and reg_w > last_new_family_wave:
            last_new_family_wave = reg_w

    waves_since_new_family = sum(1 for w in activity_waves if w > last_new_family_wave)
    cadence = int(cfg["new_family_cadence"])
    new_family_due = len(activity_waves) >= cadence and waves_since_new_family >= cadence

    eff_reserve = resolve_explore_gpu_reserve(cfg.get("explore_gpu_reserve"), cap)
    focus_gpu_budget = max(1, cap - eff_reserve) if cap > 0 else 0
    batch_fill = bool(cfg.get("batch_fill_gpus", True))
    target_parallel_jobs = cap if (batch_fill and cap > 0) else 1

    return {
        "active_focus_count": len(active_focus_lineages),
        "max_active_focus": int(cfg["max_active_focus"]),
        "focus_full": len(active_focus_lineages) >= int(cfg["max_active_focus"]),
        "wip_overflow_transition": len(active_focus_lineages) > int(cfg["max_active_focus"]),
        "wip_excess": max(0, len(active_focus_lineages) - int(cfg["max_active_focus"])),
        "active_focus_lineages": active_focus_lineages,
        "starved_p0": starved_p0,
        "max_wait_waves": int(cfg["max_wait_waves"]),
        "waves_since_new_family": waves_since_new_family,
        "new_family_cadence": cadence,
        "new_family_due": new_family_due,
        "last_new_family_wave": last_new_family_wave,
        "explore_gpu_reserve": cfg.get("explore_gpu_reserve", "auto"),
        "explore_gpu_reserve_effective": eff_reserve,
        "focus_gpu_budget": focus_gpu_budget,
        "reserve_capacity": int(cfg["reserve_capacity"]),
        "max_auto_revisits": int(cfg["max_auto_revisits"]),
        "pareto_protection": bool(cfg.get("pareto_protection", True)),
        "batch_fill_gpus": batch_fill,
        "max_gpus": cap,
        "target_parallel_jobs": target_parallel_jobs,
    }


def format_launch_config_table(spec=None, sched_cfg=None, daemon_args=None, meta=None, email_status=None):
    """Render complete startup parameter confirmation table (research mode, compute, scheduling, watchdogs)."""
    spec = spec or {}
    meta = meta or {}
    cfg = dict(sched_cfg) if sched_cfg is not None else resolve_scheduling_config(spec, daemon_args=daemon_args, meta=meta)

    mode = (
        getattr(daemon_args, "research_mode", None)
        or meta.get("research_mode")
        or spec.get("research_mode")
        or "conservative"
    )
    mode_conf = meta.get("mode_confirmed_by_user")
    if mode_conf is None and spec.get("mode_history"):
        mode_conf = "true"
    dev_domains = meta.get("development_domains") if "development_domains" in meta else spec.get("development_domains", [])
    conf_domains = meta.get("confirmation_domains") if "confirmation_domains" in meta else spec.get("confirmation_domains", [])

    max_gpus = (
        getattr(daemon_args, "max_gpus", None)
        if daemon_args is not None and getattr(daemon_args, "max_gpus", None) is not None
        else meta.get("max_gpus", spec.get("max_gpus", "-"))
    )
    max_hours = (
        getattr(daemon_args, "max_hours", None)
        if daemon_args is not None and getattr(daemon_args, "max_hours", None) is not None
        else meta.get("max_hours", "-")
    )
    max_waves = (
        getattr(daemon_args, "max_waves", None)
        if daemon_args is not None and getattr(daemon_args, "max_waves", None) is not None
        else meta.get("max_waves", "-")
    )
    profile = (
        getattr(daemon_args, "profile", None)
        if daemon_args is not None and getattr(daemon_args, "profile", None) is not None
        else meta.get("profile", "")
    )
    effort = (
        getattr(daemon_args, "reasoning_effort", None)
        if daemon_args is not None and getattr(daemon_args, "reasoning_effort", None) is not None
        else meta.get("reasoning_effort", "")
    )
    tier_display = profile or ("fixed:" + str(effort) if effort else "-")
    model = (
        getattr(daemon_args, "model", None)
        if daemon_args is not None and hasattr(daemon_args, "model")
        else meta.get("model", "gpt-6.3-astra")
    )
    svc_tier = (
        getattr(daemon_args, "service_tier", None)
        if daemon_args is not None and hasattr(daemon_args, "service_tier")
        else meta.get("service_tier", "")
    )
    gh_repo = (
        (getattr(daemon_args, "github_repo", "") or meta.get("github_repo") or spec.get("github_repo") or "none")
    )
    sync_gh = bool(getattr(daemon_args, "sync_github", False)) if daemon_args is not None else (
        str(gh_repo).strip().lower() not in ("", "none", "local", "local-only")
    )

    stall_min = getattr(daemon_args, "stall_minutes", 25) if daemon_args is not None else 25
    nan_lines = getattr(daemon_args, "nan_kill_lines", 5) if daemon_args is not None else 5
    max_repairs = getattr(daemon_args, "max_repairs_per_run", 2) if daemon_args is not None else 2
    max_predispatch = getattr(daemon_args, "max_predispatch_recoveries", 2) if daemon_args is not None else 2

    res_raw = cfg.get("explore_gpu_reserve", "auto")
    res_eff = cfg.get("explore_gpu_reserve_effective", 0)
    try:
        g_int = int(max_gpus)
    except Exception:
        g_int = 0
    focus_gpus = max(1, g_int - int(res_eff)) if g_int > 0 else "-"

    rows = [
        ("研究模式 (research_mode)", "{} (confirmed={})".format(mode, mode_conf or "true")),
        ("开发域 / 确认域", "dev={} | confirm={}".format(dev_domains or [], conf_domains or [])),
        ("最大并发卡数 (max_gpus)", "{}".format(max_gpus)),
        ("时长 / 波次预算", "max_hours={} | max_waves={}".format(max_hours or "unlimited", max_waves or "unlimited")),
        ("推理档位 / 模型 / 加速", "{} | model={} | service_tier={}".format(tier_display, model or "inherit", svc_tier or "standard")),
        ("GitHub 同步", "{} (sync={})".format(gh_repo, "on" if sync_gh else "off")),
        ("在研攻坚谱系上限 (M)", "{} 条 (INCUBATE / DEEPEN 并发上限)".format(cfg["max_active_focus"])),
        ("防饿死等待上限 (W_max)", "{} 波 (超限自动升为 P0 强制抢占)".format(cfg["max_wait_waves"])),
        ("单谱系孵化实验上限", "{} 次".format(cfg["incubation_trials"])),
        ("候选池容量 / 自动复审上限", "容量 {} 个 | 每个节点自动最多复审 {} 次".format(cfg["reserve_capacity"], cfg["max_auto_revisits"])),
        ("新方向探索保底 (explore_gpu_reserve / new_family_cadence)", "设置={} (当前生效保留 {} 张探索专卡, 重点方向最多 {} 卡) | 连续 {} 波无新家族强制插入".format(
            res_raw, res_eff, focus_gpus, cfg["new_family_cadence"])),
        (
            "Pareto 保护 / 多卡批量填槽",
            "pareto_protection={} | batch_fill_gpus={}".format(
                "ON (提示：次指标/切片提升防误杀；若小切片噪声大可由 Critic 附 --pareto-override-reason 覆盖或启 --no-pareto-protection)"
                if cfg["pareto_protection"]
                else "OFF",
                "ON" if cfg["batch_fill_gpus"] else "OFF",
            ),
        ),
        ("看门狗与自愈", "stall={}m | nan_lines={} | repairs={} | predispatch={}".format(
            stall_min, nan_lines, max_repairs, max_predispatch)),
    ]
    if email_status:
        rows.append(("QQ/SMTP 自提醒", str(email_status)))

    lines = [
        "### CCF-A Autoresearch 启动参数确认表",
        "| 参数项 | 当前设定 |",
        "|---|---|",
    ]
    for k, v in rows:
        lines.append("| {} | {} |".format(k, str(v).replace("|", "/")))
    return "\n".join(lines)


def mode_issues(meta, spec=None, daemon_args=None):
    """Unmarked historical projects can resume unchanged. New projects never inherit a mode."""
    selected = meta.get("research_mode")
    saved = (spec or {}).get("research_mode")
    requested = getattr(daemon_args, "research_mode", None)
    if (spec and "research_mode" not in spec and "research_mode" not in meta
            and not requested and spec.get("schema_version") in (1, 2)):
        return []
    errors = []
    if selected not in MODES or str(meta.get("mode_confirmed_by_user")).lower() != "true":
        errors.append("必须由用户明确选择 conservative 或 aggressive，并确认 mode_confirmed_by_user。")
    if spec is not None and selected != saved:
        errors.append("任务书与项目的研究模式不一致。请使用 switch-mode 在波次边界切换。")
    if requested is not None and requested != selected:
        errors.append("--research-mode 与任务书不一致。")
    dev, hold = (meta.get(k) or [] for k in ("development_domains", "confirmation_domains"))
    if not all(isinstance(x, list) and all(isinstance(d, str) and d.strip() for d in x)
               and len(set(x)) == len(x) for x in (dev, hold)):
        errors.append("开发域与确认域必须使用不重复的列表。")
    elif {d.strip().casefold() for d in dev + (spec or {}).get("used_development_domains", [])} & {
            d.strip().casefold() for d in hold}:
        errors.append("已用于开发的数据不能再作为独立确认域。")
    if spec and spec.get("research_mode") in MODES:
        for field in ("development_domains", "confirmation_domains"):
            if (meta.get(field) or []) != spec.get(field, []):
                errors.append("Domain scope changed. Use switch-mode to record a new confirmed contract.")
    return errors


def contract(meta, spec, now, wave):
    mode = meta["research_mode"]
    previous = spec.get("research_mode", "conservative" if spec.get("created_at") else None)
    dev = list(meta.get("development_domains") or [])
    history = list(spec.get("mode_history", []))
    history.append(dict(previous=previous, mode=mode, after_wave=wave, timestamp=now,
                        confirmed_by_user=True, development_domains=dev))
    return dict(research_mode=mode, mode_history=history, development_domains=dev,
                confirmation_domains=meta.get("confirmation_domains") or [],
                used_development_domains=sorted(set(spec.get("used_development_domains", [])
                                                     + spec.get("development_domains", []) + dev)))


def screening_issues(spec, node, domains):
    issues = []
    if spec.get("research_mode") != "aggressive":
        issues.append("Stage E requires aggressive mode")
    if not domains or not set(domains).issubset(spec.get("development_domains", [])):
        issues.append("Undeclared development domain")
    if node.get("stage") != "A" or node.get("is_baseline") or not node.get("metrics"):
        issues.append("Stage E requires completed non-baseline Stage A evidence")
    if node.get("status") not in ("completed", "keep", "milestone", "revisiting"):
        issues.append("No live Stage A candidate")
    if not node.get("fidelity_verified"):
        issues.append("Verify implementation fidelity first")
    if ((node.get("diagnostics") or {}).get("stability") or {}).get("catastrophic_collapse"):
        issues.append("Catastrophic collapse")
    return issues


def signal_summary(by_domain, thresholds):
    """Input is domain -> source -> paired metric deltas, all expressed as utility gains."""
    if not by_domain or not thresholds:
        raise ValueError("Empty panel or missing thresholds")
    sources = sorted(next(iter(by_domain.values())))
    if not sources or any(sorted(row) != sources for row in by_domain.values()):
        raise ValueError("Unpaired development panel")
    def mean(values):
        vals = list(values)
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("Nonfinite metric")
        return sum(vals) / len(vals)
    by_src = {s: mean(row[s]["bacc"] for row in by_domain.values()) for s in sources}
    by_dom = {d: mean(v["bacc"] for v in row.values()) for d, row in by_domain.items()}
    gains = dict(macro_bacc=mean(by_src.values()), single_source=max(by_src.values()),
                 single_domain=max(by_dom.values()),
                 macro_auroc=mean(v["auroc"] for row in by_domain.values() for v in row.values()))
    if "worst_domain" in thresholds:
        candidate = [mean(v["candidate_bacc"] for v in row.values()) for row in by_domain.values()]
        baseline = [mean(v["reference_bacc"] for v in row.values()) for row in by_domain.values()]
        gains["worst_domain"] = min(candidate) - min(baseline)
    signals = [k for k, limit in thresholds.items() if gains[k] >= limit]
    return dict(gains=gains, signals=signals, by_source=by_src, by_domain=by_dom,
                suggested_verdict="INCUBATE" if signals else "DIAGNOSE")


def agenda(tree, spec, wave):
    """Soft budget priorities. A grant is spent only by a new registered Stage A child."""
    policy = load_policy("aggressive")
    counts = {k: 0 for k in policy["exploration_budget"]}
    entries = [n for n in tree.get("nodes", {}).values()
               if n.get("research_mode") == "aggressive" and n.get("stage") == "A" and not n.get("is_baseline")]
    for node in entries:
        key = node.get("exploration_track")
        if key in counts:
            counts[key] += 1
    deficit = {k: (sum(counts.values()) + 1) * pct / 100 - counts[k]
               for k, pct in policy["exploration_budget"].items()}
    recent = [n for n in entries if n.get("registered_wave", 0) > wave - policy["diversity_window"]]
    families = sorted({n.get("method_family") for n in recent if n.get("method_family")})
    # Include newly screened legacy nodes. Their source creation predates the mode change.
    screened = [n for n in tree.get("nodes", {}).values() if n.get("stage_e")
                and 0 < n["stage_e"].get("wave",0) < wave]
    waves = sorted({n["stage_e"]["wave"] for n in screened}, reverse=True)[:policy["stagnant_waves"]]
    stale = len(waves) == policy["stagnant_waves"] and not any(
        n["stage_e"].get("signals") for n in screened if n["stage_e"]["wave"] in waves)
    return dict(counts=counts, last_screen=max(waves, default=0), first_screen=min(waves,default=0), next_priority=max(deficit, key=deficit.get), recent_families=families,
                need_diversity=len(families) < policy["min_families"], stagnant=stale)


def role_prompt(spec, tree, wave, role):
    if spec.get("research_mode") != "aggressive":
        return ""
    policy = load_policy("aggressive")
    return """
[Active research policy: aggressive, independent of reasoning effort]
%s
Read references/aggressive.md in the active ccf-autoresearch skill. Stage E is frozen, low-cost
development inference only on these authorized domains: %s. Never train, fit thresholds or
calibrate on them. No implicit domain access. Preserve locks, leakage checks and all evidence.
EXPLORE permits a faithful Stage A candidate to be screened even with negative source gain.
INCUBATE grants at most %d follow-up trials per lineage for partial, novel or discordant signals.
Use record-review --fidelity-verified only after evidence checks. No B approval with either verdict.
Use check-stage-e before screening. Separate the E ledger from the source objective. Review signal,
negative transfer and counterexamples first. Formal B still needs DEEPEN and check-stage-b.
Stage C requires an explicitly authorized fresh holdout, frozen plan and independent approval.
For add-node use --method-family and --exploration-track. Use substantively different hypotheses,
paired branch combinations and explicit falsifiers. Revisit literature after three stagnant screens.
Budget targets (percent of exploration trials): %s. Current planning data: %s. Role: %s.
""" % (policy["role"], json.dumps(spec.get("development_domains", []), ensure_ascii=False),
       policy["incubation_trials"], json.dumps(policy["exploration_budget"]),
       json.dumps(agenda(tree, spec, wave), ensure_ascii=False), role)
