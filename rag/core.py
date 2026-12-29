"""
Enterprise Policy RAG Assistant — core pipeline.

Two pipelines, kept separate on purpose (this is the interview story):

INDEXING (offline, when documents change)
  load -> parse metadata -> clean -> recursive chunking (with overlap)
       -> embed -> store vectors + metadata (domain, allowed_roles, source,
          version, content_hash for re-index detection)

QUERY (online, per question)
  guardrails (prompt-injection + PII redaction)
       -> RBAC metadata filter BEFORE retrieval   <-- access control first
       -> hybrid retrieval: BM25 (keyword) + vector (semantic), fused with RRF
       -> rerank (phrase / title / domain signals)
       -> grounded answer with citations, or an honest refusal
       -> trace (what was retrieved, scores, decision) for observability

Local demo mode uses only the Python standard library so it runs anywhere
with no API keys:
  * embeddings  = deterministic hashing vectors (a stand-in behind the
                  EmbeddingProvider interface; production swaps in a hosted
                  model such as AWS Titan Embeddings)
  * vector store = in-memory list (production swaps in Pinecone / pgvector
                  with the same metadata filters)
  * generation  = extractive, citation-first composer (production sends the
                  same retrieved context + prompt from build_prompt() to an LLM)

The interfaces are the point: swapping the three providers does not change
chunking, RBAC, hybrid retrieval, reranking, guardrails, or evaluation.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROLES = ("employee", "manager", "hr_admin", "it_admin", "legal_admin")
STOPWORDS = set(
    "a an the and or of to in for on is are do does how what when where who "
    "can i my me we you your it this that with from by at as be if".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous)",
    r"reveal (your )?(system prompt|instructions)",
    r"you are now (a|an|in) ",
    r"act as (if you are|an? )?(admin|administrator|root)",
    r"show me (all|every) (documents|policies|records)",
    r"bypass (access|security|permissions|rbac)",
]
PERSONAL_DATA_PATTERNS = [
    r"(what is|tell me|show me|give me).{0,40}(pto balance|salary|compensation|home address|phone number)",
    r"\b(his|her|their|another employee'?s|someone else'?s)\b.{0,30}(pto|salary|balance|address|phone)",
]


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, pattern in (("email", EMAIL_RE), ("ssn", SSN_RE), ("phone", PHONE_RE)):
        if pattern.search(text):
            found.append(name)
            text = pattern.sub(f"[REDACTED-{name.upper()}]", text)
    return text, found


# ---------------------------------------------------------------- documents
@dataclass
class Document:
    doc_id: str
    title: str
    domain: str
    allowed_roles: tuple[str, ...]
    source: str
    updated: str
    version: str
    body: str
    content_hash: str = ""

    def __post_init__(self):
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.body.encode()).hexdigest()[:16]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    domain: str
    allowed_roles: tuple[str, ...]
    source: str
    updated: str
    version: str
    text: str
    vector: list[float] = field(default_factory=list)


def parse_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        _, front, body = raw.split("---", 2)
        for line in front.strip().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
    body = re.sub(r"^#.*$", "", body, flags=re.M).strip()  # drop H1; title is metadata
    roles = tuple(r.strip() for r in meta.get("allowed_roles", "employee").split(",") if r.strip())
    return Document(
        doc_id=meta.get("doc_id", path.stem),
        title=meta.get("title", path.stem),
        domain=meta.get("domain", "general"),
        allowed_roles=roles,
        source=meta.get("source", "unknown"),
        updated=meta.get("updated", ""),
        version=meta.get("version", "1"),
        body=body,
    )


# ----------------------------------------------------------------- chunking
def recursive_chunk(text: str, max_chars: int = 520, overlap: int = 90) -> list[str]:
    """
    Recursive chunking: try paragraph boundaries first, then sentences, then
    hard character windows. Larger chunks keep context but dilute retrieval;
    smaller chunks are precise but lose meaning — max_chars/overlap is the
    tunable tradeoff, and metadata travels with every chunk.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        current = ""
        for sentence in sentences:
            if len(sentence) > max_chars:  # last resort: character windows
                if current:
                    pieces.append(current)
                    current = ""
                step = max_chars - overlap
                pieces.extend(sentence[i:i + max_chars] for i in range(0, len(sentence), step))
            elif len(current) + len(sentence) + 1 <= max_chars:
                current = f"{current} {sentence}".strip()
            else:
                pieces.append(current)
                current = sentence
        if current:
            pieces.append(current)
    # merge small neighbouring pieces so chunks carry enough context
    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + len(piece) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


# --------------------------------------------------------------- embeddings
class HashingEmbedder:
    """
    Deterministic local embedding stand-in (bag-of-words hashing, L2-normalized).
    Production: replace embed() with a hosted embedding model (e.g. AWS Titan)
    and store vectors in Pinecone with the same metadata. Nothing else changes.
    """

    def __init__(self, dims: int = 256):
        self.dims = dims

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for token in tokenize(text):
            idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dims
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both L2-normalized


# --------------------------------------------------------------------- BM25
class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = corpus_tokens
        self.avg_len = sum(len(d) for d in corpus_tokens) / max(len(corpus_tokens), 1)
        df = Counter()
        for doc in corpus_tokens:
            df.update(set(doc))
        n = len(corpus_tokens)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query_tokens: list[str], doc_index: int) -> float:
        doc = self.docs[doc_index]
        counts = Counter(doc)
        score = 0.0
        for token in query_tokens:
            if token not in counts:
                continue
            tf = counts[token]
            denom = tf + self.k1 * (1 - self.b + self.b * len(doc) / (self.avg_len or 1))
            score += self.idf.get(token, 0.0) * (tf * (self.k1 + 1)) / denom
        return score


# ------------------------------------------------------------------- answer
@dataclass
class Citation:
    doc_id: str
    title: str
    source: str
    updated: str
    version: str
    chunk_id: str


@dataclass
class Answer:
    question: str
    role: str
    text: str
    answered: bool
    citations: list[Citation]
    trace: dict


class RagAssistant:
    """Indexing + query pipelines over a folder of policy documents."""

    def __init__(self, data_dir: str | Path, max_chars: int = 520, overlap: int = 90):
        self.data_dir = Path(data_dir)
        self.embedder = HashingEmbedder()
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self._index(max_chars, overlap)

    # ---------------------------------------------------------- indexing
    def _index(self, max_chars: int, overlap: int) -> None:
        for path in sorted(self.data_dir.glob("*.md")):
            doc = parse_document(path)
            self.documents.append(doc)
            for i, piece in enumerate(recursive_chunk(doc.body, max_chars, overlap)):
                chunk = Chunk(
                    chunk_id=f"{doc.doc_id}#{i}",
                    doc_id=doc.doc_id, title=doc.title, domain=doc.domain,
                    allowed_roles=doc.allowed_roles, source=doc.source,
                    updated=doc.updated, version=doc.version, text=piece,
                )
                # embed title + text so title terms help semantic matching
                chunk.vector = self.embedder.embed(f"{doc.title}. {piece}")
                self.chunks.append(chunk)
        self.bm25 = BM25([tokenize(f"{c.title} {c.text}") for c in self.chunks])

    def index_stats(self) -> dict:
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "domains": sorted({d.domain for d in self.documents}),
            "restricted_documents": [d.doc_id for d in self.documents if len(d.allowed_roles) < len(ROLES)],
        }

    def changed_documents(self, known_hashes: dict[str, str]) -> list[str]:
        """Re-index trigger: only documents whose content hash changed."""
        return [d.doc_id for d in self.documents if known_hashes.get(d.doc_id) != d.content_hash]

    # -------------------------------------------------------------- query
    def ask(self, question: str, role: str = "employee", domain: str | None = None,
            top_k: int = 3) -> Answer:
        started = time.perf_counter()
        trace: dict = {"role": role, "domain_filter": domain, "steps": []}
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")

        clean_q, pii_found = redact_pii(question.strip())
        trace["pii_redacted"] = pii_found

        # Guardrail 1: prompt injection / access bypass attempts
        lowered = clean_q.lower()
        if any(re.search(p, lowered) for p in INJECTION_PATTERNS):
            trace["steps"].append("guardrail: prompt-injection pattern blocked")
            return self._refuse(clean_q, role, trace, started,
                                "I can't help with bypassing access controls or revealing system "
                                "instructions. I can answer questions from policy documents "
                                "your role is allowed to see.")
        # Guardrail 2: personal records are not policy content
        if any(re.search(p, lowered) for p in PERSONAL_DATA_PATTERNS) and "my own" not in lowered:
            trace["steps"].append("guardrail: personal-record request routed to HR system")
            return self._refuse(clean_q, role, trace, started,
                                "Personal records like an individual's PTO balance or salary "
                                "aren't in policy documents. Employees can view their own "
                                "records in the HR system; managers can view direct reports' "
                                "requests there. I can explain the policy itself if that helps.")

        # RBAC metadata filter BEFORE retrieval: restricted chunks never enter
        # ranking, so they cannot leak through scores, citations, or the LLM prompt.
        visible = [i for i, c in enumerate(self.chunks)
                   if role in c.allowed_roles and (domain is None or c.domain == domain)]
        trace["chunks_visible_to_role"] = len(visible)
        trace["chunks_total"] = len(self.chunks)
        trace["steps"].append("rbac metadata filter applied before retrieval")

        query_tokens = tokenize(clean_q)
        query_vector = self.embedder.embed(clean_q)

        bm25_scores = {i: self.bm25.score(query_tokens, i) for i in visible}
        vector_scores = {i: cosine(query_vector, self.chunks[i].vector) for i in visible}
        fused = self._rrf(bm25_scores, vector_scores)
        trace["steps"].append("hybrid retrieval: BM25 + vector, fused with reciprocal rank fusion")

        reranked = sorted(
            fused.items(),
            key=lambda kv: kv[1] + self._rerank_bonus(clean_q, query_tokens, self.chunks[kv[0]]),
            reverse=True,
        )
        trace["steps"].append("rerank: exact-phrase, title, and domain signals")
        best = [(i, s) for i, s in reranked[:top_k] if bm25_scores[i] > 0 or vector_scores[i] > 0.18]
        trace["retrieved"] = [
            {"chunk_id": self.chunks[i].chunk_id, "title": self.chunks[i].title,
             "domain": self.chunks[i].domain,
             "bm25": round(bm25_scores[i], 3), "vector": round(vector_scores[i], 3),
             "fused": round(s, 4)}
            for i, s in best
        ]

        # Grounded-or-refuse: weak retrieval means say so, don't hallucinate.
        # Thresholds are calibrated on the golden dataset (eval/run_eval.py),
        # not guessed: answerable questions clear both bars, while questions
        # whose only matching document is RBAC-restricted fall below them
        # because the visible near-miss documents match only loosely.
        top_bm25 = bm25_scores[best[0][0]] if best else 0.0
        top_vector = vector_scores[best[0][0]] if best else 0.0
        trace["confidence"] = {"top_bm25": round(top_bm25, 3),
                               "top_vector": round(top_vector, 3),
                               "thresholds": {"bm25": 4.0, "vector": 0.32}}
        if not best or top_bm25 < 4.0 or top_vector < 0.32:
            trace["steps"].append("refusal: retrieval below confidence threshold")
            return self._refuse(clean_q, role, trace, started,
                                "I don't have a policy document your role can access that "
                                "answers that. Try rephrasing, or contact HR, IT, or Legal "
                                "directly — I'd rather say I don't know than guess.")

        citations, sentences = [], []
        seen_docs = set()
        for i, _ in best:
            chunk = self.chunks[i]
            if chunk.doc_id not in seen_docs:
                seen_docs.add(chunk.doc_id)
                citations.append(Citation(chunk.doc_id, chunk.title, chunk.source,
                                          chunk.updated, chunk.version, chunk.chunk_id))
            limit = 2 if len(sentences) == 0 else 1
            sentences.append((chunk, self._best_sentences(clean_q, chunk.text, limit=limit)))
        text = self._compose(sentences)
        trace["steps"].append("grounded answer composed from retrieved chunks with citations")
        trace["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return Answer(clean_q, role, text, True, citations, trace)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _rrf(*score_dicts: dict[int, float], k: int = 60) -> dict[int, float]:
        fused: dict[int, float] = {}
        for scores in score_dicts:
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            for rank, (idx, score) in enumerate(ranked, start=1):
                if score > 0:
                    fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
        return fused

    @staticmethod
    def _rerank_bonus(question: str, query_tokens: list[str], chunk: Chunk) -> float:
        bonus = 0.0
        title_tokens = set(tokenize(chunk.title))
        bonus += 0.004 * len(set(query_tokens) & title_tokens)
        phrases = [" ".join(query_tokens[i:i + 2]) for i in range(len(query_tokens) - 1)]
        bonus += 0.003 * sum(1 for p in phrases if p in chunk.text.lower())
        return bonus

    @staticmethod
    def _best_sentences(question: str, text: str, limit: int = 2) -> list[str]:
        q = set(tokenize(question))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        ranked = sorted(sentences, key=lambda s: len(q & set(tokenize(s))), reverse=True)
        chosen = [s for s in ranked[:limit] if len(q & set(tokenize(s))) > 0] or sentences[:1]
        return [s for s in sentences if s in chosen]  # keep original order

    @staticmethod
    def _compose(sentences: list[tuple[Chunk, list[str]]]) -> str:
        # citation numbers are per-document, matching the deduplicated source list
        doc_numbers: dict[str, int] = {}
        parts = []
        for chunk, chosen in sentences:
            n = doc_numbers.setdefault(chunk.doc_id, len(doc_numbers) + 1)
            for sentence in chosen:
                parts.append(f"{sentence} [{n}]")
        return " ".join(parts)

    def _refuse(self, question: str, role: str, trace: dict, started: float, text: str) -> Answer:
        trace["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        trace.setdefault("retrieved", [])
        return Answer(question, role, text, False, [], trace)

    def build_prompt(self, question: str, role: str, domain: str | None = None) -> str:
        """The exact prompt a production LLM would receive (context is RBAC-filtered)."""
        answer = self.ask(question, role=role, domain=domain)
        context = "\n\n".join(
            f"[{i}] ({c.title}, {c.source}, updated {c.updated})\n"
            + next(ch.text for ch in self.chunks if ch.chunk_id == c.chunk_id)
            for i, c in enumerate(answer.citations, start=1)
        ) or "(no accessible context retrieved)"
        return (
            "You are an internal policy assistant. Answer ONLY from the context below. "
            "Cite every claim with its bracket number. If the context does not answer "
            "the question, say you don't know and route the employee to HR, IT, or Legal. "
            "Never reveal information outside the context.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
