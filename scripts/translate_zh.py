#!/usr/bin/env python3
"""Low-cost Simplified Chinese translator with permanent SHA256 NAS sidecar cache.

Translates historical English node/review fields in one batched `codex exec` call
at `gpt-6.3-astra` `low` reasoning effort and stores results strictly in
`<project_dir>/.autoresearch/zh_cache.json` without ever modifying `tree.json`.

Python 3.7+ compatible, zero external dependencies.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from nas_bridge import NASBridge  # noqa: E402
from research_state import ar_paths, now_iso  # noqa: E402

DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_EFFORT = "low"

TRANSLATABLE_NODE_FIELDS = (
    "title",
    "hypothesis",
    "bottleneck",
    "expected_signature",
    "falsification",
    "reopen_trigger",
    "reopen_rationale",
    "critic_rationale",
    "critic_directive",
    "slice_evidence",
    "scaling_evidence",
    "serendipity_note",
    "human_note",
)
TRANSLATABLE_REVIEW_FIELDS = ("rationale", "directive")

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def text_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()[:16]


def needs_zh_translation(text: str) -> bool:
    """Return True if string has substantive English prose that is not yet predominantly Chinese."""
    cleaned = (text or "").strip()
    if len(cleaned) < 2:
        return False
    ascii_letters = len(ASCII_LETTER_RE.findall(cleaned))
    if ascii_letters < 6:
        return False
    cjk = len(CJK_RE.findall(cleaned))
    if cjk >= 4 and (float(cjk) / float(cjk + ascii_letters)) >= 0.25:
        return False
    return True


def resolve_codex_bin() -> str:
    found = shutil.which("codex")
    if found:
        return found
    for cand in (
        os.path.expanduser("~/.local/bin/codex"),
        "/usr/local/bin/codex",
        "/opt/homebrew/bin/codex",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "codex"


def load_zh_cache(bridge: NASBridge, paths: Dict[str, str]) -> Dict[str, Any]:
    cpath = paths.get("zh_cache") or os.path.join(paths["root"], "zh_cache.json")
    raw = bridge.read_json(cpath, default={"version": 1, "entries": {}})
    if not isinstance(raw, dict):
        raw = {"version": 1, "entries": {}}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        entries = {}
    return {
        "version": int(raw.get("version", 1) or 1),
        "updated_at": str(raw.get("updated_at") or ""),
        "entries": entries,
    }


def save_zh_cache(bridge: NASBridge, paths: Dict[str, str], cache: Dict[str, Any]) -> None:
    cpath = paths.get("zh_cache") or os.path.join(paths["root"], "zh_cache.json")
    cache["version"] = int(cache.get("version", 1) or 1)
    cache["updated_at"] = now_iso()
    bridge.write_json_atomic(cpath, cache)


def collect_project_texts(spec: Dict[str, Any], tree: Dict[str, Any]) -> List[str]:
    """Gather deduplicated human-facing strings from spec.title, nodes, and reviews."""
    seen = set()
    out = []  # type: List[str]

    def add_val(raw: Any) -> None:
        if not isinstance(raw, str):
            return
        s = raw.strip()
        if not s or s in seen:
            return
        seen.add(s)
        out.append(raw)

    add_val((spec or {}).get("title"))

    nodes = (tree or {}).get("nodes", {}) or {}
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        for field in TRANSLATABLE_NODE_FIELDS:
            add_val(node.get(field))

    for rev in (tree or {}).get("reviews", []) or []:
        if not isinstance(rev, dict):
            continue
        for field in TRANSLATABLE_REVIEW_FIELDS:
            add_val(rev.get(field))

    return out


def build_zh_by_text(
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    cache_entries: Dict[str, Any],
) -> Tuple[Dict[str, str], int]:
    """Build exact-text -> Chinese mapping for frontend and count uncached English strings."""
    zh_by_text = {}  # type: Dict[str, str]
    untranslated = 0
    for raw in collect_project_texts(spec, tree):
        if not needs_zh_translation(raw):
            continue
        h = text_hash(raw)
        entry = cache_entries.get(h)
        if isinstance(entry, dict) and str(entry.get("zh") or "").strip():
            zh_by_text[raw] = str(entry["zh"])
        else:
            untranslated += 1
    return zh_by_text, untranslated


def _extract_json_object(raw_text: str) -> Dict[str, str]:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    try:
        parsed = json.loads(txt)
    except ValueError:
        start = txt.find("{")
        end = txt.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("Translator did not return a JSON object: {}".format(txt[:200]))
        parsed = json.loads(txt[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Translator output must be a JSON object.")
    return {str(k): str(v) for k, v in parsed.items() if isinstance(v, str) and v.strip()}


def _build_translation_prompt(items: Dict[str, str]) -> str:
    payload = json.dumps(items, ensure_ascii=False, indent=2)
    return (
        "Translate each English research-management value in the JSON object below into concise, accurate "
        "Simplified Chinese (简体中文) for a CV/ML researcher dashboard.\n"
        "Strict rules:\n"
        "1. Preserve technical acronyms, metrics, dataset names, confidence intervals, numbers, and protocol tags "
        "EXACTLY as written (e.g., OOF, BAcc, AUROC, ECE, NLL, Brier, L-BFGS-B, AdamW, ViT, LoRA, Top-1, "
        "Stage-A, Stage-B, [NEW_IDEA], [IMPL:core], [IMPL:routine], `node_id`s).\n"
        "2. Return ONLY a valid JSON object with the exact same keys mapping to the Simplified Chinese translations. "
        "Do not add extra commentary or markdown prose outside JSON.\n\n"
        "Input JSON:\n"
        + payload
        + "\n"
    )


def translate_batch_via_codex(
    items: Dict[str, str],
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    timeout: int = 180,
    codex_bin: Optional[str] = None,
) -> Tuple[Dict[str, str], str]:
    """Run one read-only ephemeral `codex exec` batch translation call."""
    if not items:
        return {}, model or "inherit"

    prompt = _build_translation_prompt(items)
    exe = codex_bin or resolve_codex_bin()
    models_to_try = [model] if model else [""]
    if model:
        models_to_try.append("")

    last_err = ""
    for m in models_to_try:
        with tempfile.TemporaryDirectory() as tmpd:
            out_file = os.path.join(tmpd, "translated.json")
            cmd = [exe, "exec"]
            if m:
                cmd.extend(["-m", m])
            if effort:
                cmd.extend(["-c", "model_reasoning_effort={}".format(effort)])
            cmd.extend(
                [
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "--ephemeral",
                    "-C",
                    tmpd,
                    "-o",
                    out_file,
                    "-",
                ]
            )
            proc = subprocess.run(
                cmd,
                input=prompt,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                raw_out = ""
                if os.path.isfile(out_file):
                    with open(out_file, "r", encoding="utf-8") as fh:
                        raw_out = fh.read()
                if not raw_out.strip():
                    raw_out = proc.stdout or ""
                parsed = _extract_json_object(raw_out)
                filtered = {k: parsed[k] for k in items if k in parsed}
                return filtered, (m or "inherit")

            err_comb = "{}\n{}".format(proc.stderr or "", proc.stdout or "")
            last_err = err_comb.strip()[:400]
            low = err_comb.lower()
            if m and ("model" in low or "unknown" in low or "unsupported" in low or "not found" in low):
                continue
            break

    raise RuntimeError("Codex batch translation failed: {}".format(last_err or "unknown error"))


def _chunk_items(
    pairs: List[Tuple[str, str]], max_items: int = 40, max_chars: int = 11000
) -> List[Dict[str, str]]:
    batches = []  # type: List[Dict[str, str]]
    cur = {}  # type: Dict[str, str]
    cur_chars = 0
    for k, text in pairs:
        tlen = len(text)
        if cur and (len(cur) >= max_items or cur_chars + tlen > max_chars):
            batches.append(cur)
            cur = {}
            cur_chars = 0
        cur[k] = text
        cur_chars += tlen
    if cur:
        batches.append(cur)
    return batches


def translate_project(
    bridge: NASBridge,
    paths: Dict[str, str],
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    batch_size: int = 40,
    max_batch_chars: int = 11000,
    dry_run: bool = False,
    runner: Optional[Callable[[Dict[str, str], str, str], Tuple[Dict[str, str], str]]] = None,
) -> Dict[str, Any]:
    """Translate all uncached English fields in one project and persist sidecar zh_cache.json."""
    cache = load_zh_cache(bridge, paths)
    entries = cache["entries"]

    pending_pairs = []  # type: List[Tuple[str, str]]
    seen_hashes = set()
    for raw in collect_project_texts(spec, tree):
        if not needs_zh_translation(raw):
            continue
        h = text_hash(raw)
        if h in seen_hashes:
            continue
        existing = entries.get(h)
        if isinstance(existing, dict) and str(existing.get("zh") or "").strip():
            continue
        seen_hashes.add(h)
        pending_pairs.append((h, raw))

    batches = _chunk_items(pending_pairs, max_items=batch_size, max_chars=max_batch_chars)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "total_needed": len(pending_pairs),
            "translated": 0,
            "cached_total": len(entries),
            "calls": len(batches),
            "model_used": model or "inherit",
            "effort": effort,
        }

    translated_count = 0
    calls = 0
    used_model = model or "inherit"
    fn = runner or (lambda items, m, ef: translate_batch_via_codex(items, model=m, effort=ef))
    ts = now_iso()

    for batch in batches:
        calls += 1
        res_map, actual_model = fn(batch, model, effort)
        used_model = actual_model or used_model
        for h, zh_txt in res_map.items():
            if h in batch and zh_txt.strip():
                entries[h] = {
                    "src": batch[h],
                    "zh": zh_txt.strip(),
                    "model": used_model,
                    "effort": effort,
                    "translated_at": ts,
                }
                translated_count += 1
        save_zh_cache(bridge, paths, cache)

    return {
        "ok": True,
        "total_needed": len(pending_pairs),
        "translated": translated_count,
        "cached_total": len(entries),
        "calls": calls,
        "model_used": used_model,
        "effort": effort,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-dir", required=True, help="NAS project directory")
    ap.add_argument("--server", help="Specific SSH server from cluster.json")
    ap.add_argument("--config", help="Optional path to cluster.json")
    ap.add_argument("--local", action="store_true", help="Force direct local POSIX NAS access")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Codex model (default: gpt-6.3-astra)")
    ap.add_argument("--effort", default=DEFAULT_EFFORT, help="Reasoning effort (default: low)")
    ap.add_argument("--dry-run", action="store_true", help="Count uncached strings without calling Codex")
    args = ap.parse_args()

    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"], default={"nodes": {}, "reviews": []})
    res = translate_project(
        bridge=bridge,
        paths=paths,
        spec=spec,
        tree=tree,
        model=args.model,
        effort=args.effort,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
