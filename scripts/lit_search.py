#!/usr/bin/env python3
"""Dual-channel literature & GitHub mining helper for ccf-autoresearch.

Queries free public research APIs (arXiv, Semantic Scholar, OpenReview) and
GitHub CLI (`gh`), complementing Codex's native web search.
Persists all search bundles and Inspiration Cards directly onto NAS (never Mac).

Python 3.7+ compatible, zero external pip dependencies.
"""

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from nas_bridge import NASBridge  # noqa: E402


USER_AGENT = "ccf-autoresearch-lit/1.0 (+https://github.com/openai/codex)"


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned[:48] or "query"


def http_get_text(
    url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 12
) -> str:
    """Direct-first HTTP GET for tiny JSON/XML metadata APIs, with optional proxy env fallback."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError:
        raise
    except Exception as direct_exc:
        # If direct API calls stall/timeout on a restricted server, retry via optional proxy env var
        # (RGO_PROXY_URL / https_proxy / http_proxy).
        proxy_url = (
            os.environ.get("RGO_PROXY_URL")
            or os.environ.get("https_proxy")
            or os.environ.get("http_proxy")
            or ""
        )
        if not proxy_url:
            raise direct_exc
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
        req2 = urllib.request.Request(url, headers=req_headers)
        try:
            with opener.open(req2, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            raise direct_exc


def search_arxiv(
    query: str,
    categories: str = "cs.CV,cs.LG,cs.CL,cs.AI",
    max_results: int = 8,
    sort_by: str = "relevance",
) -> Dict[str, Any]:
    terms = ["all:{}".format(query.strip())]
    cats = [c.strip() for c in categories.split(",") if c.strip()]
    if cats:
        cat_expr = " OR ".join("cat:{}".format(c) for c in cats)
        search_q = "({}) AND ({})".format(" AND ".join(terms), cat_expr)
    else:
        search_q = " AND ".join(terms)

    params = urllib.parse.urlencode(
        {
            "search_query": search_q,
            "start": 0,
            "max_results": int(max_results),
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
    )
    url = "https://export.arxiv.org/api/query?{}".format(params)
    try:
        xml_text = http_get_text(url, timeout=25)
        root = ET.fromstring(xml_text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        items = []  # type: List[Dict[str, Any]]
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            summary_el = entry.find("atom:summary", ns)
            id_el = entry.find("atom:id", ns)
            pub_el = entry.find("atom:published", ns)
            authors = [
                (a.find("atom:name", ns).text or "").strip()
                for a in entry.findall("atom:author", ns)
                if a.find("atom:name", ns) is not None
            ]
            entry_cats = [
                c.attrib.get("term", "")
                for c in entry.findall("atom:category", ns)
            ]
            title = re.sub(r"\s+", " ", (title_el.text or "").strip()) if title_el is not None else ""
            summary = re.sub(r"\s+", " ", (summary_el.text or "").strip()) if summary_el is not None else ""
            url_id = (id_el.text or "").strip() if id_el is not None else ""
            published = (pub_el.text or "")[:10] if pub_el is not None else ""
            items.append(
                {
                    "title": title,
                    "authors": authors[:5],
                    "published": published,
                    "categories": entry_cats[:4],
                    "url": url_id,
                    "abstract": summary[:600],
                }
            )
        return {"source": "arxiv", "ok": True, "count": len(items), "items": items}
    except Exception as exc:
        return {"source": "arxiv", "ok": False, "error": str(exc), "items": []}


def _openalex_reconstruct_abstract(inv_idx: Optional[Dict[str, List[int]]]) -> str:
    if not isinstance(inv_idx, dict) or not inv_idx:
        return ""
    pos_map = {}  # type: Dict[int, str]
    for word, positions in inv_idx.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pos_map[pos] = word
    return " ".join(pos_map[i] for i in sorted(pos_map.keys()))


def search_openalex(
    query: str,
    min_year: Optional[int] = None,
    max_results: int = 8,
) -> Dict[str, Any]:
    params = {
        "search": query,
        "per-page": int(max_results),
        "sort": "relevance_score:desc",
    }  # type: Dict[str, Any]
    if min_year:
        params["filter"] = "from_publication_date:{}-01-01".format(int(min_year))
    url = "https://api.openalex.org/works?{}".format(urllib.parse.urlencode(params))
    try:
        data = json.loads(http_get_text(url, timeout=25))
        items = []  # type: List[Dict[str, Any]]
        for w in data.get("results", []):
            loc = w.get("primary_location") or {}
            src = (loc.get("source") or {}) if isinstance(loc, dict) else {}
            oa = w.get("open_access") or {}
            abstract = _openalex_reconstruct_abstract(w.get("abstract_inverted_index"))
            items.append(
                {
                    "paperId": w.get("id", ""),
                    "title": w.get("title") or w.get("display_name") or "",
                    "year": w.get("publication_year"),
                    "venue": src.get("display_name") or "",
                    "citations": w.get("cited_by_count", 0),
                    "url": w.get("doi") or w.get("id") or "",
                    "pdf_url": oa.get("oa_url", "") if isinstance(oa, dict) else "",
                    "abstract": abstract[:600],
                }
            )
        return {
            "source": "openalex",
            "ok": True,
            "count": len(items),
            "items": items,
        }
    except Exception as exc:
        return {"source": "openalex", "ok": False, "error": str(exc), "items": []}


def search_semantic_scholar(
    query: str = "",
    paper_id: str = "",
    hop: str = "search",
    min_year: Optional[int] = None,
    max_results: int = 8,
) -> Dict[str, Any]:
    fields = "paperId,title,year,venue,citationCount,url,abstract,openAccessPdf"
    headers = {}  # type: Dict[str, str]
    api_key = os.environ.get("S2_API_KEY") or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key

    try:
        if paper_id and hop in ("citations", "references"):
            rel_fields = "paperId,title,year,venue,citationCount,url,abstract"
            params = urllib.parse.urlencode(
                {"fields": rel_fields, "limit": int(max_results)}
            )
            url = "https://api.semanticscholar.org/graph/v1/paper/{}/{}?{}".format(
                urllib.parse.quote(paper_id), hop, params
            )
            data = json.loads(http_get_text(url, headers=headers, timeout=25))
            raw_list = data.get("data", [])
            key_name = "citingPaper" if hop == "citations" else "citedPaper"
            papers = [x.get(key_name, {}) for x in raw_list if x.get(key_name)]
        else:
            q_params = {
                "query": query,
                "limit": int(max_results),
                "fields": fields,
            }  # type: Dict[str, Any]
            if min_year:
                q_params["year"] = "{}-".format(int(min_year))
            url = "https://api.semanticscholar.org/graph/v1/paper/search?{}".format(
                urllib.parse.urlencode(q_params)
            )
            data = json.loads(http_get_text(url, headers=headers, timeout=25))
            papers = data.get("data", [])

        items = []  # type: List[Dict[str, Any]]
        for p in papers:
            abstract = (p.get("abstract") or "").replace("\n", " ").strip()
            pdf_obj = p.get("openAccessPdf") or {}
            items.append(
                {
                    "paperId": p.get("paperId", ""),
                    "title": p.get("title", ""),
                    "year": p.get("year"),
                    "venue": p.get("venue") or "",
                    "citations": p.get("citationCount", 0),
                    "url": p.get("url") or "",
                    "pdf_url": pdf_obj.get("url", "") if isinstance(pdf_obj, dict) else "",
                    "abstract": abstract[:600],
                }
            )
        return {
            "source": "semantic_scholar",
            "ok": True,
            "count": len(items),
            "items": items,
        }
    except urllib.error.HTTPError as exc:
        if exc.code == 429 and query and hop == "search":
            # Graceful fallback to OpenAlex when unauthenticated S2 is rate-limited
            fb = search_openalex(query, min_year=min_year, max_results=max_results)
            if fb.get("ok"):
                fb["note"] = "Fallback from Semantic Scholar HTTP 429 (set S2_API_KEY for direct S2)"
                return fb
        msg = "HTTP {} ({})".format(exc.code, exc.reason)
        if exc.code == 429:
            msg += " - rate limited; retry later or set S2_API_KEY"
        return {"source": "semantic_scholar", "ok": False, "error": msg, "items": []}
    except Exception as exc:
        return {"source": "semantic_scholar", "ok": False, "error": str(exc), "items": []}


def _or_val(content: Dict[str, Any], key: str) -> str:
    val = content.get(key, "")
    if isinstance(val, dict) and "value" in val:
        val = val["value"]
    if isinstance(val, list):
        return ", ".join(str(x) for x in val)
    return str(val or "")


def search_openreview(
    query: str,
    venue_filter: str = "",
    max_results: int = 8,
    with_reviews: bool = False,
) -> Dict[str, Any]:
    params = {
        "term": query,
        "limit": int(max_results),
        "content": "all",
        "source": "forum",
    }  # type: Dict[str, Any]
    if venue_filter:
        params["group"] = venue_filter
    url = "https://api2.openreview.net/notes/search?{}".format(
        urllib.parse.urlencode(params)
    )
    try:
        data = json.loads(http_get_text(url, timeout=25))
        notes = data.get("notes", [])
        items = []  # type: List[Dict[str, Any]]
        for n in notes[:max_results]:
            content = n.get("content") or {}
            title = _or_val(content, "title").strip()
            if not title:
                continue
            forum_id = n.get("forum") or n.get("id") or ""
            venue = _or_val(content, "venue") or _or_val(content, "venueid")
            abstract = re.sub(r"\s+", " ", _or_val(content, "abstract").strip())
            entry = {
                "forum_id": forum_id,
                "title": title,
                "venue": venue,
                "url": "https://openreview.net/forum?id={}".format(forum_id)
                if forum_id
                else "",
                "abstract": abstract[:500],
                "review_snippets": [],
            }  # type: Dict[str, Any]

            if with_reviews and forum_id:
                try:
                    r_url = "https://api2.openreview.net/notes?{}".format(
                        urllib.parse.urlencode({"forum": forum_id, "limit": 20})
                    )
                    r_data = json.loads(http_get_text(r_url, timeout=15))
                    for rn in r_data.get("notes", []):
                        rc = rn.get("content") or {}
                        weak = _or_val(rc, "weaknesses").strip()
                        rating = _or_val(rc, "rating").strip()
                        if weak:
                            entry["review_snippets"].append(
                                {
                                    "rating": rating,
                                    "weaknesses": re.sub(r"\s+", " ", weak)[:320],
                                }
                            )
                        if len(entry["review_snippets"]) >= 3:
                            break
                except Exception:
                    pass
            items.append(entry)
        return {"source": "openreview", "ok": True, "count": len(items), "items": items}
    except Exception as exc:
        return {"source": "openreview", "ok": False, "error": str(exc), "items": []}


def _search_github_rest_api(
    query: str,
    mode: str = "repos",
    language: str = "python",
    max_results: int = 8,
) -> Dict[str, Any]:
    """Pure stdlib GitHub REST API fallback when `gh` CLI is not installed (e.g. on Linux GPU servers)."""
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = "Bearer {}".format(token)

    q = query.strip()
    if mode == "repos":
        if language:
            q = "{} language:{}".format(q, language)
        endpoint = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": q, "sort": "stars", "order": "desc", "per_page": int(max_results)}
        )
    elif mode == "issues":
        endpoint = "https://api.github.com/search/issues?" + urllib.parse.urlencode(
            {"q": q, "per_page": int(max_results)}
        )
    else:
        if not token:
            return {
                "source": "github_code",
                "ok": False,
                "error": "GitHub code search requires `gh` CLI or GITHUB_TOKEN/GH_TOKEN env var.",
                "items": [],
            }
        if language:
            q = "{} language:{}".format(q, language)
        endpoint = "https://api.github.com/search/code?" + urllib.parse.urlencode(
            {"q": q, "per_page": int(max_results)}
        )

    try:
        data = json.loads(http_get_text(endpoint, headers=headers, timeout=25))
        raw_items = data.get("items", [])[:max_results]
        normalized = []  # type: List[Dict[str, Any]]
        if mode == "repos":
            for it in raw_items:
                normalized.append(
                    {
                        "fullName": it.get("full_name", ""),
                        "description": it.get("description") or "",
                        "stargazersCount": it.get("stargazers_count", 0),
                        "updatedAt": it.get("updated_at") or "",
                        "url": it.get("html_url") or "",
                    }
                )
        elif mode == "issues":
            for it in raw_items:
                repo_url = it.get("repository_url") or ""
                repo_name = "/".join(repo_url.rstrip("/").split("/")[-2:]) if repo_url else ""
                normalized.append(
                    {
                        "repository": {"nameWithOwner": repo_name},
                        "title": it.get("title") or "",
                        "state": it.get("state") or "",
                        "url": it.get("html_url") or "",
                        "updatedAt": it.get("updated_at") or "",
                    }
                )
        else:
            for it in raw_items:
                repo_name = (it.get("repository") or {}).get("full_name", "")
                normalized.append(
                    {
                        "repository": {"nameWithOwner": repo_name},
                        "path": it.get("path") or "",
                        "url": it.get("html_url") or "",
                    }
                )
        return {
            "source": "github_{}".format(mode),
            "ok": True,
            "count": len(normalized),
            "items": normalized,
        }
    except Exception as exc:
        return {
            "source": "github_{}".format(mode),
            "ok": False,
            "error": "GitHub REST fallback failed: {}".format(exc),
            "items": [],
        }


def search_github(
    query: str,
    mode: str = "repos",
    language: str = "python",
    max_results: int = 8,
) -> Dict[str, Any]:
    if mode == "repos":
        cmd = [
            "gh",
            "search",
            "repos",
            query,
            "--limit",
            str(max_results),
            "--sort",
            "stars",
            "--json",
            "fullName,description,stargazersCount,updatedAt,url",
        ]
        if language:
            cmd.extend(["--language", language])
    elif mode == "code":
        cmd = [
            "gh",
            "search",
            "code",
            query,
            "--limit",
            str(max_results),
            "--json",
            "repository,path,url,textMatches",
        ]
        if language:
            cmd.extend(["--language", language])
    else:
        cmd = [
            "gh",
            "search",
            "issues",
            query,
            "--limit",
            str(max_results),
            "--json",
            "repository,title,state,url,updatedAt",
        ]

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return _search_github_rest_api(query, mode=mode, language=language, max_results=max_results)
        raw = json.loads(proc.stdout or "[]")
        return {
            "source": "github_{}".format(mode),
            "ok": True,
            "count": len(raw),
            "items": raw,
        }
    except FileNotFoundError:
        return _search_github_rest_api(query, mode=mode, language=language, max_results=max_results)
    except Exception:
        return _search_github_rest_api(query, mode=mode, language=language, max_results=max_results)


def format_bundle_markdown(
    title: str, tracks: List[Tuple[str, List[Dict[str, Any]]]]
) -> str:
    lines = [
        "# Literature & GitHub Mining Digest: {}".format(title),
        "- **Timestamp**: `{}`".format(now_iso()),
        "",
    ]
    for track_name, blocks in tracks:
        lines.append("## {}".format(track_name))
        lines.append("")
        for blk in blocks:
            src = blk.get("source", "unknown")
            if not blk.get("ok"):
                lines.append("- **{}**: *(unavailable: {})*".format(src, blk.get("error")))
                continue
            lines.append("### {} ({} hits)".format(src, blk.get("count", 0)))
            for idx, it in enumerate(blk.get("items", []), 1):
                if src == "arxiv":
                    lines.append(
                        "{}. **{}** ({}) — `{}`\n   - URL: {}\n   - Abstract: {}".format(
                            idx,
                            it.get("title"),
                            it.get("published"),
                            ",".join(it.get("categories") or []),
                            it.get("url"),
                            (it.get("abstract") or "")[:260],
                        )
                    )
                elif src in ("semantic_scholar", "openalex"):
                    lines.append(
                        "{}. **{}** ({}, {}, cites={}) — {}\n   - Abstract: {}".format(
                            idx,
                            it.get("title"),
                            it.get("venue") or "N/A",
                            it.get("year") or "N/A",
                            it.get("citations", 0),
                            it.get("url") or it.get("paperId"),
                            (it.get("abstract") or "")[:260],
                        )
                    )
                elif src == "openreview":
                    lines.append(
                        "{}. **{}** ({}) — {}".format(
                            idx, it.get("title"), it.get("venue") or "OpenReview", it.get("url")
                        )
                    )
                    if it.get("review_snippets"):
                        for rs in it["review_snippets"]:
                            lines.append(
                                "   - Reviewer Weakness (rating={}): {}".format(
                                    rs.get("rating", "-"), rs.get("weaknesses", "")
                                )
                            )
                elif src == "github_repos":
                    lines.append(
                        "{}. **{}** (★{}, updated {}) — {}\n   - {}".format(
                            idx,
                            it.get("fullName"),
                            it.get("stargazersCount", 0),
                            (it.get("updatedAt") or "")[:10],
                            it.get("url"),
                            (it.get("description") or "")[:200],
                        )
                    )
                elif src == "github_code":
                    repo_name = (it.get("repository") or {}).get("nameWithOwner", "")
                    lines.append(
                        "{}. `{}:{}` — {}".format(
                            idx, repo_name, it.get("path", ""), it.get("url", "")
                        )
                    )
                else:
                    repo_name = (it.get("repository") or {}).get("nameWithOwner", "")
                    lines.append(
                        "{}. [{}] `{}`: {} — {}".format(
                            idx,
                            it.get("state", ""),
                            repo_name,
                            it.get("title", ""),
                            it.get("url", ""),
                        )
                    )
            lines.append("")
    return "\n".join(lines)


def save_to_nas_if_requested(
    args: argparse.Namespace, slug: str, md_text: str, raw_payload: Dict[str, Any]
) -> Optional[Dict[str, str]]:
    if not getattr(args, "project_dir", None):
        return None
    bridge = NASBridge(
        args.project_dir,
        server=getattr(args, "server", None),
        config_path=getattr(args, "config", None),
        force_local=bool(getattr(args, "local", False)),
    )
    lit_dir = bridge.join(".autoresearch", "literature")
    bridge.mkdir_p(lit_dir)
    stem = "{}_{}".format(now_stamp(), slugify(slug))
    md_path = posixpath.join(lit_dir, "{}.md".format(stem))
    json_path = posixpath.join(lit_dir, "{}.json".format(stem))
    bridge.write_text_atomic(md_path, md_text)
    bridge.write_json_atomic(json_path, raw_payload)
    return {"md": md_path, "json": json_path}


def cmd_single(args: argparse.Namespace) -> int:
    if args.command == "arxiv":
        res = search_arxiv(
            args.query,
            categories=args.categories,
            max_results=args.max_results,
            sort_by=args.sort_by,
        )
    elif args.command == "s2":
        res = search_semantic_scholar(
            query=args.query or "",
            paper_id=args.paper_id or "",
            hop=args.hop,
            min_year=args.min_year,
            max_results=args.max_results,
        )
    elif args.command == "openreview":
        res = search_openreview(
            args.query,
            venue_filter=args.venue,
            max_results=args.max_results,
            with_reviews=args.with_reviews,
        )
    else:
        res = search_github(
            args.query,
            mode=args.mode,
            language=args.language,
            max_results=args.max_results,
        )

    md = format_bundle_markdown(args.query or args.paper_id or args.command, [(args.command, [res])])
    saved = save_to_nas_if_requested(args, args.tag or args.query or args.command, md, res)
    if args.format == "json":
        out = dict(res)
        if saved:
            out["saved_on_nas"] = saved
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(md)
        if saved:
            print("Saved on NAS: {}".format(json.dumps(saved, ensure_ascii=False)))
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    tracks = []  # type: List[Tuple[str, List[Dict[str, Any]]]]
    payload = {"timestamp": now_iso(), "near_query": args.query, "cross_query": args.cross_query, "tracks": {}}  # type: Dict[str, Any]

    near_blocks = [
        search_arxiv(args.query, categories=args.categories, max_results=args.max_results),
        search_semantic_scholar(args.query, min_year=args.min_year, max_results=args.max_results),
        search_openreview(args.query, max_results=args.max_results, with_reviews=args.with_reviews),
        search_github(args.query, mode="repos", language="python", max_results=args.max_results),
    ]
    tracks.append(("Track A — Near-Field SOTA & Competitor Audit ({})".format(args.query), near_blocks))
    payload["tracks"]["near_field"] = near_blocks

    if args.cross_query:
        cross_blocks = [
            search_arxiv(
                args.cross_query,
                categories="cs.LG,cs.CV,cs.CL,cs.AI,stat.ML",
                max_results=args.max_results,
            ),
            search_semantic_scholar(
                args.cross_query,
                min_year=args.cross_min_year,
                max_results=args.max_results,
            ),
            search_openreview(
                args.cross_query,
                max_results=args.max_results,
                with_reviews=args.with_reviews,
            ),
            search_github(
                args.cross_query, mode="repos", language="python", max_results=min(args.max_results, 6)
            ),
        ]
        tracks.append(
            (
                "Track B — Cross-Domain Structural Analogy ({})".format(args.cross_query),
                cross_blocks,
            )
        )
        payload["tracks"]["cross_domain"] = cross_blocks

    md = format_bundle_markdown(args.tag or args.query, tracks)
    saved = save_to_nas_if_requested(args, args.tag or args.query, md, payload)
    print(md)
    if saved:
        print("Saved on NAS: {}".format(json.dumps(saved, ensure_ascii=False)))
    return 0


def cmd_add_card(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    cards_path = bridge.join(".autoresearch", "literature", "inspiration_cards.md")
    if not bridge.isfile(cards_path):
        bridge.write_text_atomic(cards_path, "# Cross-Domain & Literature Inspiration Cards\n")

    card = (
        "\n### Card: {name} ({ts})\n"
        "- **Source**: {source}\n"
        "- **Domain Origin**: {origin}\n"
        "- **Structural Problem Solved**: {problem}\n"
        "- **Core Mechanism**: {mechanism}\n"
        "- **Mapping to Our Failure Slice**: {mapping}\n"
        "- **Anti-Frankenstein Check**: {anti_frank}\n"
        "- **Minimal Stage-A Diff**: {diff}\n"
        "- **Key Risk / Convergence Note**: {risk}\n"
    ).format(
        name=args.name,
        ts=now_iso(),
        source=args.source,
        origin=args.domain_origin,
        problem=args.structural_problem,
        mechanism=args.core_mechanism,
        mapping=args.failure_mapping,
        anti_frank=args.anti_frankenstein,
        diff=args.minimal_diff,
        risk=args.risk,
    )
    bridge.append_text(cards_path, card)
    print(json.dumps({"appended_card": args.name, "nas_path": cards_path}, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-source arXiv/SemanticScholar/OpenReview/GitHub mining tool (NAS-persisted)."
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_nas_opts(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--project-dir", help="Optional NAS project dir to persist digest under .autoresearch/literature/")
        sp.add_argument("--server", help="Optional SSH server from cluster.json")
        sp.add_argument("--config", help="Optional cluster.json path")
        sp.add_argument("--local", action="store_true", help="Force local POSIX access")
        sp.add_argument("--tag", default="", help="Filename slug when saving to NAS")
        sp.add_argument("--format", choices=["md", "json"], default="md")

    sp_ax = sub.add_parser("arxiv", help="Search arXiv Atom API")
    add_nas_opts(sp_ax)
    sp_ax.add_argument("--query", required=True)
    sp_ax.add_argument("--categories", default="cs.CV,cs.LG,cs.CL,cs.AI")
    sp_ax.add_argument("--max-results", type=int, default=8)
    sp_ax.add_argument("--sort-by", choices=["relevance", "submittedDate", "lastUpdatedDate"], default="relevance")
    sp_ax.set_defaults(func=cmd_single)

    sp_s2 = sub.add_parser("s2", help="Search Semantic Scholar or hop citations/references")
    add_nas_opts(sp_s2)
    sp_s2.add_argument("--query", default="")
    sp_s2.add_argument("--paper-id", default="", help="S2 paperId / ARXIV:<id> for citation/reference hopping")
    sp_s2.add_argument("--hop", choices=["search", "citations", "references"], default="search")
    sp_s2.add_argument("--min-year", type=int, default=None)
    sp_s2.add_argument("--max-results", type=int, default=8)
    sp_s2.set_defaults(func=cmd_single)

    sp_or = sub.add_parser("openreview", help="Search OpenReview papers and reviewer critiques")
    add_nas_opts(sp_or)
    sp_or.add_argument("--query", required=True)
    sp_or.add_argument("--venue", default="", help="Optional OpenReview group filter")
    sp_or.add_argument("--max-results", type=int, default=8)
    sp_or.add_argument("--with-reviews", action="store_true", help="Also fetch reviewer weaknesses/ratings")
    sp_or.set_defaults(func=cmd_single)

    sp_gh = sub.add_parser("github", help="Search GitHub repos, code, or issues via gh CLI")
    add_nas_opts(sp_gh)
    sp_gh.add_argument("--query", required=True)
    sp_gh.add_argument("--mode", choices=["repos", "code", "issues"], default="repos")
    sp_gh.add_argument("--language", default="python")
    sp_gh.add_argument("--max-results", type=int, default=8)
    sp_gh.set_defaults(func=cmd_single)

    sp_b = sub.add_parser("bundle", help="Dual-track search (near-field + cross-domain) persisted on NAS")
    add_nas_opts(sp_b)
    sp_b.add_argument("--query", required=True, help="Track A near-field query")
    sp_b.add_argument("--cross-query", default="", help="Track B de-domainized structural bottleneck query")
    sp_b.add_argument("--categories", default="cs.CV,cs.LG,cs.CL,cs.AI")
    sp_b.add_argument("--min-year", type=int, default=2023)
    sp_b.add_argument("--cross-min-year", type=int, default=2020)
    sp_b.add_argument("--max-results", type=int, default=6)
    sp_b.add_argument("--with-reviews", action="store_true")
    sp_b.set_defaults(func=cmd_bundle)

    sp_c = sub.add_parser("add-card", help="Append a structured Inspiration Card to NAS")
    sp_c.add_argument("--project-dir", required=True)
    sp_c.add_argument("--server", help="Optional SSH server")
    sp_c.add_argument("--config", help="Optional cluster.json path")
    sp_c.add_argument("--local", action="store_true")
    sp_c.add_argument("--name", required=True)
    sp_c.add_argument("--source", required=True)
    sp_c.add_argument("--domain-origin", required=True)
    sp_c.add_argument("--structural-problem", required=True)
    sp_c.add_argument("--core-mechanism", required=True)
    sp_c.add_argument("--failure-mapping", required=True)
    sp_c.add_argument("--anti-frankenstein", required=True)
    sp_c.add_argument("--minimal-diff", required=True)
    sp_c.add_argument("--risk", required=True)
    sp_c.set_defaults(func=cmd_add_card)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
