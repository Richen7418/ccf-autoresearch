"""Evidence-only scheduling. No dispatch, role approval, or mutation of research records."""
from collections import Counter
import hashlib
import json
import posixpath
import re

import research_policy as policy

PIVOTS = ("PIVOT_LOCAL", "PIVOT_BRANCH", "PIVOT_GLOBAL")
TRACKS = ("new_mechanism", "incubation", "cross_branch", "high_risk", "refutation")
CLOSED = {"pruned", "pivoted", "parked", "evicted_from_reserve", "crash", "reframe_alert"}
FIELDS = ("family", "hypothesis", "basis", "design", "expected", "falsifier", "when", "fallback")
NEXT = {"EXPLORE", "DEEPEN", "EXTEND", "DIAGNOSE", "INCUBATE"}


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def norm(text):
    return " ".join(str(text or "").casefold().split())


def fingerprint(stage, family, hypothesis, config, parent=""):
    # Keep identity, scientific mechanism and exact experimental settings distinct.
    return digest([stage, norm(family), norm(hypothesis), config, parent or ""])


def node_key(n):
    return fingerprint(n.get("stage", "A"), n.get("method_family"), n.get("hypothesis"),
                       n.get("experiment_config", {}), n.get("parent_id"))


def queue_key(it):
    return fingerprint(it["stage"], it["family"], it["hypothesis"], it["config"], it.get("parent"))


def validate_queue(items, tree, spec, cap):
    max_cards = max(5, min(int(cap or 5), 8))
    if not isinstance(items, list) or not 3 <= len(items) <= max_cards:
        raise ValueError("expected 3-{} advisory experiments".format(max_cards))
    nodes = tree.get("nodes", {})
    keys = {node_key(n) for n in nodes.values()}
    seen = set()
    clean = []
    for raw in items:
        if not isinstance(raw, dict) or not all(isinstance(raw.get(k), str)
                and 0 < len(raw[k].strip()) <= 500 for k in FIELDS):
            raise ValueError("incomplete plan card")
        it = {k: raw[k].strip() for k in FIELDS}
        it.update({k: raw.get(k) for k in ("stage", "track", "parent", "config", "gpus")})
        if (it["stage"] not in ("A","B","E") or it["track"] not in TRACKS
                or type(it["gpus"]) is not int or not 1 <= it["gpus"] <= cap
                or not isinstance(it["config"], dict) or not it["config"]
                or len(encode(it["config"])) > 1200):
            raise ValueError("invalid plan stage, track, config or GPU request")
        if it["stage"]=="A" and it["parent"] is None and "baseline_stage_a" in nodes:
            it["parent"]="baseline_stage_a"
        parent = it["parent"]
        if parent is not None and (not isinstance(parent, str) or parent not in nodes):
            raise ValueError("unknown parent")
        if it["stage"] == "E":
            if (not parent or spec.get("research_mode") != "aggressive"
                    or not spec.get("development_domains") or nodes[parent].get("stage_e")
                    or nodes[parent].get("stage")!="A" or nodes[parent].get("is_baseline")):
                raise ValueError("invalid screen proposal")
            identity = ("E", parent)
        elif it["stage"] == "B":
            if (not parent or nodes[parent].get("stage") != "A" or nodes[parent].get("is_baseline")):
                raise ValueError("invalid stage B proposal")
            identity = ("B", parent, queue_key(it))
        else:
            identity = ("A", queue_key(it))
        if identity in seen or queue_key(it) in keys:
            raise ValueError("duplicate experiment")
        seen.add(identity)
        it["id"] = queue_key(it)[:20]
        clean.append(it)
    return clean


def parse_note(note, tree, spec, cap):
    match = re.search(r"(?ms)^BEGIN_QUEUE\s*\n(.+?)\nEND_QUEUE\s*$", note)
    if not match:
        raise ValueError("missing BEGIN_QUEUE / END_QUEUE")
    return validate_queue(json.loads(match.group(1)), tree, spec, cap)


def eligible_screens(tree, spec, submitted=()):
    if spec.get("research_mode") != "aggressive":
        return []
    domains = spec.get("development_domains", [])
    result = []
    for k, n in tree.get("nodes", {}).items():
        if (n.get("critic_verdict") == "EXPLORE" and k not in submitted and not n.get("stage_e")
                and not policy.screening_issues(spec, n, domains)):
            result.append(k)
    return sorted(result, key=lambda k: (not tree["nodes"][k].get("human_priority"),
                                         -int(tree["nodes"][k].get("registered_wave", 0)), k))


def queue_view(items, tree, spec, cap, submitted=()):
    nodes = tree.get("nodes", {})
    used = {n.get("plan_id") for n in nodes.values()}
    keys = {node_key(n) for n in nodes.values()}
    ready = eligible_screens(tree, spec, submitted)
    result = []
    for it in items:
        if not isinstance(it,dict) or not it.get("id") or it["id"]!=queue_key(it)[:20]:
            raise ValueError("unvalidated planning card or fingerprint mismatch")
        key, parent = it["id"], it.get("parent")
        n = nodes.get(parent, {})
        root = n.get("incubation_root") or parent
        state = "candidate"
        if key in used or queue_key(it) in keys or (it["stage"]=="E" and (n.get("stage_e") or parent in submitted)):
            state = "used"
        elif parent and (not n or n.get("status") in CLOSED):
            state = "closed"
        elif it["gpus"] > cap:
            state = "over_budget"
        elif it["stage"] == "E":
            state = "recheck_gate" if parent in ready else "review"
        elif it["stage"] == "B":
            dup_b = any(
                x.get("stage") == "B"
                and (x.get("supporting_stage_a_node") == parent or x.get("parent_id") == parent)
                and node_key(x) == queue_key(it)
                for x in nodes.values()
            )
            if dup_b:
                state = "used"
            elif n.get("approve_stage_b") and n.get("critic_verdict") == "DEEPEN":
                state = "recheck_gate"
            else:
                state = "review"
        elif it["track"] == "incubation" or n.get("critic_verdict") == "INCUBATE" or n.get("incubation_root"):
            if spec.get("research_mode")!="aggressive":
                state = "review"
            elif sum(bool(root) and x.get("incubation_root")==root for x in nodes.values()) >= int(policy.resolve_scheduling_config(spec).get("incubation_trials", 3)):
                state = "spent"
            elif not root or nodes.get(root, {}).get("critic_verdict") != "INCUBATE":
                state = "review"
        result.append(dict(it, state=state))
    return result


def decision(tree, spec, wave, previous, queue, human=(), submitted=(), frontier=(), cap=1):
    """Highest-priority evidence wins. L0 only skips a planning call."""
    reviews = [r for r in tree.get("reviews", []) if r.get("wave")==wave]
    verdicts = {r["verdict"] for r in reviews}
    nodes = tree.get("nodes", {})
    if "REFRAME" in verdicts:
        raise ValueError("REFRAME requires human review")
    active = [r for r in reviews if r["verdict"] in NEXT and r.get("directive","").strip()
              and r["verdict"]!="EXPLORE" and nodes.get(r.get("node_id"),{}).get("status") not in CLOSED]
    screens = eligible_screens(tree, spec, submitted)
    ready = [q for q in queue if q["state"] in ("candidate","recheck_gate")]
    aggressive = spec.get("research_mode") == "aggressive"
    priority = policy.agenda(tree, spec, wave) if aggressive else {}
    sched = policy.analyze_scheduling_state(tree, spec, wave, max_gpus=cap)
    last = int(previous.get("last_deep", previous.get("start_wave", wave)-1))
    signals = any(nodes.get(r.get("node_id"), {}).get("serendipity_flag") or
                  "[BREAKTHROUGH]" in r.get("directive","") for r in reviews)
    reasons = []
    if any(h.get("status","active")=="active" and h.get("consumed_wave") is None
           and h.get("action","guide") in ("promote_reserve","prioritize","guide","resolve_reframe","request_stage_b")
           for h in human):
        reasons.append("human")
    if any("[NEW_IDEA]" in r.get("directive","") for r in reviews):
        reasons.append("new_idea")
    if signals:
        reasons.append("breakthrough")
    starved_set = set(sched.get("starved_p0") or [])
    if starved_set:
        def _has_exec_directive(nid):
            nd = nodes.get(nid) or {}
            if str(nd.get("status") or "") in CLOSED:
                return False
            dr = str(nd.get("critic_directive") or "").strip()
            return bool(dr) and "[NEW_IDEA]" not in dr and "[REPLAN]" not in dr
        uncovered_starved = [
            nid
            for nid in starved_set
            if not (
                any(q.get("parent") == nid for q in ready)
                or any(r.get("node_id") == nid for r in active)
                or _has_exec_directive(nid)
            )
        ]
        if uncovered_starved:
            reasons.append("starved_p0")
    if sched.get("new_family_due"):
        has_new_card = any(q.get("track") == "new_mechanism" for q in ready)
        if not has_new_card:
            reasons.append("new_family_cadence")
    pending_b = set(sched.get("stage_b_pending") or [])
    if pending_b:
        covered_b = any(q.get("stage") == "B" and q.get("parent") in pending_b for q in ready)
        if not covered_b:
            reasons.append("stage_b_graduation")
    if wave-last >= 5:
        reasons.append("five_wave_review")
    if aggressive and priority["stagnant"] and priority["first_screen"] > previous.get("stagnation_reviewed",0):
        reasons.append("three_negative_screens")
    options = bool(screens or active or ready)
    scopes = []
    for r in reviews:
        v = r["verdict"]
        if v=="PIVOT":
            # Old unscoped records are local only with a specific verified next action.
            v = r.get("pivot_scope") or ("PIVOT_LOCAL" if screens and "EXPLORE" in verdicts
                    and "[impl:routine]" in r.get("directive","").lower() else "PIVOT_GLOBAL")
        if v in PIVOTS:
            scopes.append(v)
    if "PIVOT_GLOBAL" in scopes:
        reasons.append("global")
    if not options and not ("PIVOT_BRANCH" in scopes and frontier) and (
            not frontier or not reviews or verdicts.issubset({"PARK","KILL","PIVOT"}) or scopes):
        reasons.append("exhausted")
    if not options and any(nodes.get(r.get("node_id"),{}).get("strikes",0)>=2 for r in reviews):
        reasons.append("stalled")
    if not reviews and not previous and not ready and not screens:
        reasons.append("kickoff")
    if reasons:
        level = 2
    elif ("PIVOT_BRANCH" in scopes or any("[REPLAN]" in r.get("directive","") for r in reviews)
            or not options):
        level, reasons = 1, ["branch_update"]
    else:
        level, reasons = 0, ["existing_screen" if screens else "queue" if ready else "directive"]
    return dict(wave=wave, level=level, reasons=reasons, pivots=scopes, screens=screens,
                priority=priority, scheduling=sched, candidates=[it["id"] for it in ready])


def memory(tree, wave, queue):
    nodes = tree.get("nodes", {})
    failures, winners, recent, families = [], [], [], Counter()
    for k,n in nodes.items():
        if n.get("method_family"):
            families[n["method_family"]] += 1
        if n.get("stage_e"):
            e = n["stage_e"]
            winners.append((k,e.get("gains",{})))
    best = {}
    for key in ("macro_bacc","macro_auroc","worst_domain"):
        ranked = [(val[key],k) for k,val in winners if isinstance(val.get(key),(int,float))]
        if ranked:
            best[key] = sorted(ranked, reverse=True)[:3]
    for r in tree.get("reviews",[]):
        i = r.get("node_id")
        n = nodes.get(i,{})
        item = [r.get("wave"),i,r["verdict"],(r.get("rationale") or r.get("directive") or "")[:120]]
        if wave-3 <= int(r.get("wave",0)) < wave:
            recent.append(item)
        if r["verdict"] in ("KILL","PIVOT","PARK") or r["verdict"] in PIVOTS:
            failures.append(dict(family=n.get("method_family") or n.get("parent_id"), record=item))
    relevant = {x["family"] for x in queue} | {x.get("parent") for x in queue}
    relevant.update(nodes.get(r[1],{}).get("method_family") for r in recent)
    relevant.discard(None)
    matches = [x for x in failures if x["family"] in relevant]
    return dict(recent=recent, development_leaders=best, related_failures=matches[-5:],
                last_failures=failures[-3:], family_counts=dict(families),
                fingerprints={k:node_key(n) for k,n in nodes.items()},
                archive="tree.json, reviews/, journal.md, runtime/logs/ (retrieve by node or run)")


def contract_key(spec):
    return digest([spec.get(k) for k in ("project_dir","research_mode","development_domains",
                      "confirmation_domains","eval_locks","primary_metric","direction","mode_history",
                      "stage_b_suites","stage_c_blind_suites","scheduling")])


def snapshot(bridge, paths, spec, tree, wave, cap, human, frontier, budget, extra=None):
    base = posixpath.join(paths["root"], "planning")
    old = bridge.read_json(base+"/state.json",default={})
    contract = contract_key(spec)
    if old.get("contract") != contract:
        old = {}
    extra = extra or {}
    submitted = extra.get("unavailable", [])
    try:
        view = queue_view(old.get("queue",[]),tree,spec,cap,submitted)
    except (KeyError,TypeError,ValueError):
        old = dict(old,queue_warning="invalid saved queue. Rebuild from current evidence")
        view = []
    route = decision(tree,spec,wave,old,view,human,submitted,frontier,cap=cap)
    if old.get("queue_warning") and not view and route["level"]<2 and not route["screens"]:
        route["level"]=2
        route["reasons"].append("replace_invalid_queue")
    return dict(base=base, old=old, contract=contract, route=route, queue=view, budget=budget,
                memory=memory(tree,wave,view), project=extra)


def brief(info, critic=False):
    m = info["memory"]
    view = dict(budget=info["budget"], leaders=m["development_leaders"],
                failures=m["related_failures"] or m["last_failures"],
                recent=[r[:3] for r in m["recent"][-10:]], project=info["project"].get("brief",{}))
    sched = (info.get("route") or {}).get("scheduling") or info.get("scheduling")
    if sched:
        view["scheduling"] = {
            k: sched.get(k)
            for k in (
                "active_focus_count",
                "max_active_focus",
                "focus_full",
                "wip_overflow_transition",
                "wip_excess",
                "starved_p0",
                "waves_since_new_family",
                "new_family_cadence",
                "new_family_due",
                "explore_gpu_reserve_effective",
                "focus_gpu_budget",
                "batch_fill_gpus",
                "target_parallel_jobs",
                "graduation_ready_ids",
                "stage_b_pending",
                "graduated_stage_b_count",
                "max_stage_b_candidates",
                "stage_b_slots_remaining",
            )
            if k in sched
        }
    if not critic:
        # Keep only the next actionable card (or parallel batch up to max_gpus) in full.
        candidates = [it for it in info["queue"] if it["state"] in ("candidate","recheck_gate")]
        max_gpus = int((info.get("budget") or {}).get("max_gpus", 1) or 1)
        batch_on = bool(sched.get("batch_fill_gpus", True)) if sched else True
        batch_n = min(len(candidates), max_gpus) if (batch_on and max_gpus > 1) else 1
        view.update(route=info["route"], next_card=candidates[:1],
                    alternatives=[[x["id"],x["family"],x["when"][:70]] for x in candidates[batch_n:]])
        if batch_n > 1:
            view["batch_cards"] = candidates[:batch_n]
        if info["old"].get("queue_warning"):
            view["queue_warning"]=info["old"]["queue_warning"]
    return ("\nEvidence and scheduling hints only. Never treat a plan as approval. Check live conditions, "
            "current reviews and locks before acting. Full records in .autoresearch/planning/.\n"+encode(view))


def persist(bridge, info, new_queue=None, note_path="", error=""):
    route, old, base = info["route"], info["old"], info["base"]
    wave = route["wave"]
    state = dict(old,cap=info["budget"]["max_gpus"],contract=info["contract"],start_wave=old.get("start_wave",wave),wave=wave)
    if route["level"]==2 and note_path:
        state["last_deep"] = wave
        if "three_negative_screens" in route["reasons"]:
            state["stagnation_reviewed"] = route["priority"]["last_screen"]
    if new_queue:
        state.update(queue=new_queue,queue_wave=wave,source=note_path)
    if error:
        state["queue_warning"] = error
    elif new_queue:
        state.pop("queue_warning",None)
    record = dict(route=route,budget=info["budget"],previous=info["queue"],state=state,
                  note=note_path,queue_error=error)
    bridge.mkdir_p(base+"/decisions")
    bridge.write_json_atomic(base+"/decisions/{:03d}-{}.json".format(wave,digest(record)[:16]),record)
    bridge.write_json_atomic(base+"/memory.json",info["memory"])
    if info["project"]:
        bridge.write_json_atomic(base+"/evidence.json",info["project"])
    bridge.write_json_atomic(base+"/state.json",state)
    return state
