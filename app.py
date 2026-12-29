"""
Demo web UI (standard library only). Run: python3 app.py  ->  http://localhost:8000

Demo flow for the interview:
  1. Employee asks a PTO question  -> grounded answer + citations + trace
  2. Employee asks the Legal contract-triage question -> refused (RBAC)
  3. Switch role to legal_admin, same question -> answered with citation
  4. Ask for someone else's PTO balance -> refused, routed to HR system
"""
import html
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from rag.core import ROLES, RagAssistant

ASSISTANT = RagAssistant(Path(__file__).parent / "data")
SAMPLES = [
    "How many PTO days do full-time employees accrue?",
    "How do I request access to a SharePoint site?",
    "Can I share confidential information with a vendor without an NDA?",
    "How does the Legal team triage contract review requests by risk tier?",
    "What is Priya's PTO balance?",
]

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Enterprise Policy RAG Assistant</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:860px;margin:40px auto;padding:0 20px;color:#1a1a2e}}
h1{{font-size:24px}} .sub{{color:#555}} form{{display:flex;gap:8px;flex-wrap:wrap;margin:20px 0}}
input[type=text]{{flex:1;min-width:280px;padding:10px;font-size:15px}}
select,button{{padding:10px;font-size:15px}} button{{cursor:pointer}}
.card{{border:1px solid #ddd;border-radius:10px;padding:16px 20px;margin:16px 0}}
.refused{{border-color:#e0a800;background:#fffaf0}} .src{{color:#444;font-size:14px}}
pre{{background:#f6f6f8;padding:12px;border-radius:8px;overflow:auto;font-size:12.5px}}
.sample{{display:inline-block;margin:3px;padding:6px 10px;border:1px solid #ccc;border-radius:20px;
font-size:13px;color:#333;text-decoration:none}} .sample:hover{{background:#f0f0f5}}
</style></head><body>
<h1>Enterprise Policy RAG Assistant</h1>
<p class="sub">HR / IT / Legal policy Q&amp;A over <b>mock documents</b> — hybrid BM25 + vector
retrieval, RBAC filtering before retrieval, grounded answers with citations, honest refusals.</p>
<form method="get">
<input type="text" name="q" value="{q}" placeholder="Ask a policy question...">
<select name="role">{roles}</select>
<select name="domain"><option value="">All domains</option>{domains}</select>
<button type="submit">Ask</button></form>
<div>{samples}</div>
{result}
</body></html>"""


def render(question: str, role: str, domain: str) -> str:
    roles = "".join(f'<option {"selected" if r == role else ""}>{r}</option>' for r in ROLES)
    domains = "".join(
        f'<option {"selected" if d == domain else ""}>{d}</option>' for d in ("hr", "it", "legal"))
    samples = "".join(
        f'<a class="sample" href="/?q={html.escape(s)}&role={role}">{html.escape(s)}</a>'
        for s in SAMPLES)
    result = ""
    if question:
        answer = ASSISTANT.ask(question, role=role, domain=domain or None)
        sources = "".join(
            f'<div class="src">[{i}] {html.escape(c.title)} — {html.escape(c.source)} '
            f'(updated {c.updated}, v{c.version})</div>'
            for i, c in enumerate(answer.citations, start=1))
        result = (
            f'<div class="card {"refused" if not answer.answered else ""}">'
            f"<p>{html.escape(answer.text)}</p>{sources}</div>"
            f"<h3>Retrieval trace</h3><pre>{html.escape(json.dumps(answer.trace, indent=2))}</pre>"
        )
    return PAGE.format(q=html.escape(question, quote=True), roles=roles,
                       domains=domains, samples=samples, result=result)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        params = parse_qs(urlparse(self.path).query)
        body = render(params.get("q", [""])[0], params.get("role", ["employee"])[0],
                      params.get("domain", [""])[0]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep demo output clean
        pass


if __name__ == "__main__":
    print("Enterprise Policy RAG Assistant -> http://localhost:8000  (Ctrl+C to stop)")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
