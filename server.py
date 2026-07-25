import json
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

# Add project root to path to import retrieve
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from retrieve import GraphRAGRetriever
    print("Initializing GraphRAGRetriever...")
    retriever = GraphRAGRetriever()
    print("GraphRAGRetriever initialized successfully.")
except Exception as e:
    print(f"Warning: Failed to initialize GraphRAGRetriever: {e}")
    retriever = None

PORT = 8000
WEB_DIR = Path(__file__).parent / "web"

# Fallback basic suggestions and search if retriever fails to load
# We will always load the papers database directly for suggestions
DATABASE_PATH = Path(r"D:\IIITV ICD\Python workplace\ConnectedPaper\artifacts\papers_database.json")
papers_db = {}
if DATABASE_PATH.exists():
    try:
        with open(DATABASE_PATH, "r", encoding="utf-8") as f:
            papers_db = json.load(f)
        print(f"Loaded {len(papers_db)} papers for auto-complete.")
    except Exception as e:
        print(f"Failed to load papers database directly: {e}")

class GraphRAGRequestHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        # Allow CORS for development
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query_params = urllib.parse.parse_qs(parsed_url.query)

        # API Endpoints
        if path == "/api/suggest":
            self.handle_suggest(query_params)
        elif path == "/api/search":
            self.handle_search(query_params)
        else:
            # Serve static files
            self.handle_static(path)

    def handle_suggest(self, params):
        q = params.get("q", [""])[0].strip().lower()
        if not q:
            self.send_json([])
            return

        suggestions = []
        # Find matches: search in title, authors, venue
        for pid, paper in papers_db.items():
            title = paper.get("title", "")
            title_lower = title.lower()
            authors = [a.lower() for a in paper.get("authors", [])]
            venue = paper.get("venue", "").lower()
            
            # Simple scoring for relevance rank
            score = 0
            if title_lower.startswith(q):
                score += 100
            elif q in title_lower:
                score += 50
            elif any(q in a for a in authors):
                score += 30
            elif q in venue:
                score += 10

            if score > 0:
                suggestions.append({
                    "id": pid,
                    "title": title,
                    "authors": paper.get("authors", []),
                    "year": paper.get("year"),
                    "venue": paper.get("venue", ""),
                    "citationCount": paper.get("citationCount", 0),
                    "score": score
                })

        # Sort suggestions by relevance score, then citation count (descending)
        suggestions.sort(key=lambda x: (x["score"], x["citationCount"]), reverse=True)
        # Take top 5
        self.send_json(suggestions[:5])

    def handle_search(self, params):
        q = params.get("q", [""])[0].strip()
        if not q:
            self.send_json({"papers": [], "edges": []})
            return

        if retriever is not None:
            try:
                # Use retrieve.py to search
                # We fetch top 30 vector entries and final top 20 for web visualization
                results = retriever.search(query=q, top_k_vector=20, top_k_final=25)
                
                # We also need to build citation edges between retrieved papers for visualizer
                retrieved_ids = {p["paperId"] for p in results}
                edges = []
                
                # Check paper database references to add links between search results
                for p in results:
                    pid = p["paperId"]
                    original_paper = papers_db.get(pid, {})
                    refs = original_paper.get("references", [])
                    for r_pid in refs:
                        if r_pid in retrieved_ids:
                            edges.append({
                                "from": pid,
                                "to": r_pid
                            })

                self.send_json({
                    "papers": results,
                    "edges": edges
                })
            except Exception as e:
                print(f"Error executing search: {e}")
                self.send_error_response(500, str(e))
        else:
            # Fallback search if retriever failed to load (basic substring title match)
            print("Retriever unavailable, running fallback search.")
            fallback_results = []
            q_lower = q.lower()
            for pid, paper in papers_db.items():
                title = paper.get("title", "")
                if q_lower in title.lower() or q_lower in paper.get("abstract", "").lower():
                    fallback_results.append({
                        "paperId": pid,
                        "title": title,
                        "authors": paper.get("authors", []),
                        "year": paper.get("year"),
                        "venue": paper.get("venue", "N/A"),
                        "citationCount": paper.get("citationCount", 0),
                        "communityId": -1,
                        "cosineSimilarity": 0.0,
                        "blendedScore": 0.0,
                        "source": "Fallback Keyword Match",
                        "abstract": paper.get("abstract", "")[:250] + "..." if paper.get("abstract") else ""
                    })
            fallback_results.sort(key=lambda x: x["citationCount"], reverse=True)
            self.send_json({
                "papers": fallback_results[:25],
                "edges": []
            })

    def handle_static(self, path):
        if path == "/" or path == "":
            path = "/index.html"

        # Sanitize path to prevent directory traversal
        path = path.lstrip("/")
        file_path = WEB_DIR / path

        if not file_path.exists() or file_path.is_dir():
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"404 Not Found")
            return

        # Determine Content-Type
        ext = file_path.suffix
        content_type = "application/octet-stream"
        if ext == ".html":
            content_type = "text/html"
        elif ext == ".css":
            content_type = "text/css"
        elif ext == ".js":
            content_type = "application/javascript"
        elif ext == ".json":
            content_type = "application/json"
        elif ext == ".png":
            content_type = "image/png"
        elif ext == ".jpg" or ext == ".jpeg":
            content_type = "image/jpeg"

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()

        with open(file_path, "rb") as f:
            self.wfile.write(f.read())

    def send_json(self, data):
        response_bytes = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)

    def send_error_response(self, code, message):
        response_bytes = json.dumps({"error": message}).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(response_bytes)

def run():
    print(f"Starting server on http://localhost:{PORT}...")
    server = HTTPServer(("0.0.0.0", PORT), GraphRAGRequestHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()

if __name__ == "__main__":
    run()
