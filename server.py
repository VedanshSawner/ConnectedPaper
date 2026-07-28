from __future__ import annotations
import argparse
import json
import logging
import mimetypes
import sys
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

import loader as L
from retriever import GraphRAGRetriever
import global_query as GQ

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Server")

WEB_DIR = (L.PROJECT_ROOT / "web").resolve()
DEFAULT_PORT = 8000
MAX_SUGGESTIONS = 5

retriever: GraphRAGRetriever
suggest_index: List[Tuple[str, str, str, str]] = []  # (pid, title_lower, authors_lower, venue_lower)

# Both /api/global-search and /api/graph-query need Ollama reachable.
# /api/global-search ADDITIONALLY needs community_hierarchy/summaries built.
# /api/graph-query works off raw papers_database.json, so it's available
# whenever Ollama is, even if the hierarchy was never built. Checked once at
# startup, not per-request, so a broken Ollama install fails fast at server
# start rather than on the first user's query.
llm_ready: bool = False
llm_error: str = ""
global_search_ready: bool = False
global_search_error: str = ""


def build_suggest_index(papers_db: Dict[str, Dict[str, Any]]) -> List[Tuple[str, str, str, str]]:
    index = []
    for pid, paper in papers_db.items():
        index.append((pid, (paper.get("title") or "").lower(), " | ".join(a.lower() for a in paper.get("authors", [])), (paper.get("venue") or "").lower(),))
    return index

class GraphRAGRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        logger.info("%s - %s", self.address_string(), fmt % args)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        if parsed.path == "/api/suggest":
            self.handle_suggest(params)
        elif parsed.path == "/api/search":
            self.handle_search(params)
        elif parsed.path == "/api/global-search":
            self.handle_global_search(params)
        elif parsed.path == "/api/graph-query":
            self.handle_graph_query(params)
        else:
            self.handle_static(parsed.path)

    def handle_suggest(self, params):
        q = params.get("q", [""])[0].strip().lower()
        if not q:
            self.send_json([])
            return

        matches = []
        for pid, title, authors, venue in suggest_index:
            if title.startswith(q):
                score = 100
            elif q in title:
                score = 50
            elif q in authors:
                score = 30
            elif q in venue:
                score = 10
            else:
                continue
            paper = retriever.papers_db[pid]
            matches.append({
                "id": pid,
                "title": paper.get("title", ""),
                "authors": paper.get("authors", []),
                "year": paper.get("year"),
                "venue": paper.get("venue", ""),
                "citationCount": paper.get("citationCount", 0),
                "score": score,
            })

        matches.sort(key=lambda x: (x["score"], x["citationCount"] or 0), reverse=True)
        self.send_json(matches[:MAX_SUGGESTIONS])

    def handle_search(self, params):
        q = params.get("q", [""])[0].strip()
        if not q:
            self.send_json({"papers": [], "edges": []})
            return

        try:
            results = retriever.search(query=q, top_k_vector=20, top_k_final=25)
        except Exception as exc:
            logger.exception("Search failed for %r", q)
            self.send_json({"error": str(exc)}, status=500)
            return

        retrieved = {p["paperId"] for p in results}
        edges = [
            {"from": p["paperId"], "to": ref, "etype": "citation"}
            for p in results
            for ref in retriever.papers_db.get(p["paperId"], {}).get("references", [])
            if ref in retrieved and ref != p["paperId"]
        ]

        payload = [{k: v for k, v in p.items() if k not in ("abstract", "references")} for p in results]
        self.send_json({"papers": payload, "edges": edges})

    def handle_global_search(self, params):
        # 503, not 500: this is "feature unavailable in this deployment",
        # not a request-specific failure — same distinction main.py/server.py
        # already draw for missing optional artifacts elsewhere in this repo.
        if not global_search_ready:
            self.send_json({"error": f"Global search unavailable: {global_search_error}"}, status=503)
            return

        q = params.get("q", [""])[0].strip()
        if not q:
            self.send_json({"error": "missing q parameter"}, status=400)
            return

        level = params.get("level", [None])[0]
        level = int(level) if level is not None else None

        # BLOCKING: a level-1 query is ~12 sequential Ollama calls on a small
        # local model — this can take tens of seconds to minutes, nothing
        # like /api/search's local-search latency. ThreadingHTTPServer runs
        # each request on its own thread, so this doesn't block OTHER
        # requests, but the calling client needs a timeout well above what
        # /api/search needs, and a UI should show it's a long-running call
        # rather than a normal search spinner. Not addressed here: request
        # cancellation (a client that gives up doesn't stop the Ollama calls
        # already in flight), and duplicate-query caching — worth adding
        # before exposing this to more than one concurrent user.
        try:
            answer = GQ.answer_global_query(
                q, retriever.artifacts.community_hierarchy, retriever.artifacts.community_summaries, level=level,
            )
        except ValueError as exc:
            self.send_json({"error": str(exc)}, status=400)
            return
        except Exception as exc:
            logger.exception("Global search failed for %r", q)
            self.send_json({"error": str(exc)}, status=500)
            return

        self.send_json({"query": q, "level": level if level is not None else GQ.GlobalQueryConfig.LEVEL, "answer": answer})

    def handle_graph_query(self, params):
        """Answer a question scoped to a specific paper set — normally the
        paperIds a prior /api/search response returned to this same client.
        Does NOT depend on community_hierarchy.json/community_summaries.json;
        only needs Ollama, so it works even if global search is disabled.

        GET /api/graph-query?ids=id1,id2,id3&q=your+question
        """
        if not llm_ready:
            self.send_json({"error": f"Graph query unavailable: {llm_error}"}, status=503)
            return

        ids_param = params.get("ids", [""])[0]
        paper_ids = [pid for pid in ids_param.split(",") if pid.strip()]
        if not paper_ids:
            self.send_json({"error": "missing ids parameter (comma-separated paperIds)"}, status=400)
            return

        q = params.get("q", [""])[0].strip()
        if not q:
            self.send_json({"error": "missing q parameter"}, status=400)
            return

        papers = [retriever.papers_db[pid] for pid in paper_ids if pid in retriever.papers_db]
        unmatched = [pid for pid in paper_ids if pid not in retriever.papers_db]
        if not papers:
            self.send_json({"error": "none of the given ids matched a known paper"}, status=400)
            return

        # Same latency caveat as /api/global-search: this is 1-3 sequential
        # Ollama calls for a typical search-result-sized ids list, not
        # instant. Client timeout needs to reflect that.
        try:
            answer = GQ.answer_subgraph_query(q, papers)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, status=400)
            return
        except Exception as exc:
            logger.exception("Graph query failed for %r over %d papers", q, len(papers))
            self.send_json({"error": str(exc)}, status=500)
            return

        self.send_json({
            "query": q,
            "paper_count": len(papers),
            "unmatched_ids": unmatched,
            "answer": answer,
        })

    def handle_static(self, path: str):
        if path in ("/", ""):
            path = "/index.html"

        candidate = (WEB_DIR / path.lstrip("/")).resolve()
        if not candidate.is_relative_to(WEB_DIR) or not candidate.is_file():
            self.send_bytes(b"404 Not Found", "text/plain; charset=utf-8", status=404)
            return

        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self.send_bytes(
            candidate.read_bytes(),
            content_type,
            extra_headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    # helpers

    def send_json(self, data, status: int = 200):
        self.send_bytes(
            json.dumps(data).encode("utf-8"), "application/json; charset=utf-8", status=status
        )

    def send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


def _init_llm_endpoints(artifacts: L.Artifacts, model: str) -> Tuple[bool, str, bool, str]:
    """Fail fast at startup, not on the first request.
    Returns (llm_ready, llm_error, global_search_ready, global_search_error)."""
    try:
        GQ.check_ollama_ready(model)
    except RuntimeError as exc:
        return False, str(exc), False, str(exc)

    if artifacts.community_hierarchy is None or artifacts.community_summaries is None:
        return True, "", False, (
            "community_hierarchy.json / community_summaries.json not found in "
            "artifacts. Run `python -m build_pipeline.build_artifacts` then "
            "`python -m build_pipeline.build_community_summaries` (both from the "
            "repo root). (/api/graph-query is unaffected and still works.)"
        )
    return True, "", True, ""


def run(port: int = DEFAULT_PORT, llm_model: str = GQ.MODEL, open_browser: bool = True) -> None:
    global retriever, suggest_index, llm_ready, llm_error, global_search_ready, global_search_error

    try:
        artifacts = L.load_artifacts()
        retriever = GraphRAGRetriever(artifacts=artifacts)
    except Exception as exc:
        logger.error("Cannot start: retriever initialization failed.\n  %s", exc)
        sys.exit(1)

    suggest_index = build_suggest_index(retriever.papers_db)
    logger.info("Autocomplete index built for %d papers.", len(suggest_index))

    GQ.MODEL = llm_model
    llm_ready, llm_error, global_search_ready, global_search_error = _init_llm_endpoints(artifacts, llm_model)

    if llm_ready:
        logger.info("Graph query ready (/api/graph-query), model=%r.", llm_model)
    else:
        logger.warning("Graph query AND global search disabled: %s", llm_error)

    if global_search_ready:
        logger.info("Global search ready (/api/global-search), default level=%d.", GQ.GlobalQueryConfig.LEVEL)
    elif llm_ready:
        logger.warning("Global search disabled: %s", global_search_error)

    web_dir_exists = WEB_DIR.is_dir()
    if not web_dir_exists:
        logger.warning("web/ directory not found at %s — API only.", WEB_DIR)

    # ThreadingHTTPServer's constructor already binds and starts listening
    # (socket.bind + listen happen in BaseServer.__init__, before this
    # returns), so it's safe to open the browser right here, before
    # serve_forever() — a request arriving in the gap just queues on the
    # listening socket instead of failing.
    server = ThreadingHTTPServer(("0.0.0.0", port), GraphRAGRequestHandler)
    url = f"http://localhost:{port}"
    logger.info("Serving on %s", url)

    if open_browser and web_dir_exists:
        webbrowser.open(url)
    elif open_browser and not web_dir_exists:
        logger.warning("Not opening a browser — no web/ directory to serve, you'd land on a 404. Use --no-open to silence this.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down.")
    finally:
        server.server_close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the GraphRAG search server.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--llm-model", default=GQ.MODEL, help="Ollama model for /api/global-search and /api/graph-query.")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser.")
    args = parser.parse_args()
    run(args.port, args.llm_model, open_browser=not args.no_open)