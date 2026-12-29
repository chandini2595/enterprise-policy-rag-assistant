# Enterprise Policy RAG Assistant

An LLM RAG (retrieval-augmented generation) assistant that answers HR, IT, and
Legal policy questions from internal documents — with **citations**, **role-based
access control**, and **honest refusals** when the answer isn't in a document the
user is allowed to see.

> **Honest framing:** this is a portfolio/interview demo built on **mock policy
> documents** (see `data/`). It runs locally with no API keys. The architecture
> is production-shaped: the three local stand-ins (embeddings, vector store,
> answer generation) sit behind interfaces that swap for hosted services
> without changing chunking, RBAC, retrieval, guardrails, or evaluation.

## Quick start (Python 3.10+, no dependencies)

```bash
python3 app.py                     # demo UI -> http://localhost:8000
python3 -m rag.cli ask "How many PTO days do full-time employees accrue?"
python3 -m rag.cli ask "How does the Legal team triage contract review requests by risk tier?" --role employee
python3 -m rag.cli ask "How does the Legal team triage contract review requests by risk tier?" --role legal_admin
python3 eval/run_eval.py           # golden-dataset evaluation
python3 -m unittest discover tests -v
```

## The problem

Employees ask the same HR/IT/Legal questions repeatedly and search across
wikis, SharePoint, and policy portals to find answers. A plain LLM chatbot is
dangerous here: it can hallucinate policy, and it can leak restricted
documents (a Legal-only procedure, a manager-only guide) to anyone who asks.
So the design goals, in order: **access control first, grounded answers with
citations second, and a refusal instead of a guess third.**

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Indexing pipeline (offline, on document change)"]
        A[Policy docs<br/>HR / IT / Legal] --> B[Parse + metadata<br/>domain, allowed_roles,<br/>source, version, hash]
        B --> C[Recursive chunking<br/>paragraph → sentence,<br/>with overlap]
        C --> D[Embed chunks]
        D --> E[(Vector store +<br/>metadata index)]
    end
    subgraph Query["Query pipeline (online)"]
        Q[Employee question<br/>+ role] --> G[Guardrails<br/>injection + PII redaction]
        G --> F[RBAC metadata filter<br/>BEFORE retrieval]
        F --> H[Hybrid retrieval<br/>BM25 + vector, RRF fusion]
        H --> R[Rerank<br/>phrase / title / domain]
        R --> C2{Confident<br/>match?}
        C2 -- yes --> L[Grounded answer<br/>with citations]
        C2 -- no --> X[Refusal + route<br/>to HR / IT / Legal]
    end
    E --> H
    L --> T[Trace: retrieved chunks,<br/>scores, decision]
    X --> T
```

### Indexing pipeline
- Documents carry metadata: `domain`, `allowed_roles`, `source`, `updated`,
  `version`, and a content hash — so re-indexing only touches changed documents.
- **Recursive chunking** tries paragraph boundaries first, then sentences, then
  character windows, with overlap so context isn't cut mid-thought. Chunk size
  is a tradeoff: too large dilutes the retrieved context, too small loses
  semantic meaning. Every chunk keeps its document's metadata.
- Embeddings are stored with that metadata, which is what makes access
  filtering possible at query time.

### Query pipeline
1. **Guardrails** — prompt-injection patterns are blocked; emails/phones/SSNs
   in the question are redacted; requests for personal records (someone's PTO
   balance, salary) are routed to the HR system, because personal records are
   not policy content.
2. **RBAC filter before retrieval** — chunks the user's role cannot see never
   enter ranking. They can't leak through scores, citations, or the LLM prompt.
   (Filtering *after* retrieval is the classic mistake: the restricted chunk
   has already influenced the answer.)
3. **Hybrid retrieval** — BM25 keyword search catches exact terms (policy
   names, error codes, "NDA"); vector search catches paraphrases ("time off"
   vs "PTO"). Results are fused with reciprocal rank fusion.
4. **Reranking** — exact-phrase, title, and domain signals reorder the fused list.
5. **Grounded-or-refuse** — if the best match is below a confidence threshold
   calibrated on the golden dataset, the assistant refuses and routes the
   employee to the right team instead of hallucinating.
6. **Trace** — every answer records visible/total chunks, retrieved chunks with
   BM25/vector/fused scores, and the decision, for debugging and audit.

## Evaluation

`eval/golden_dataset.jsonl` holds 20 labeled cases: answerable questions with
their expected source document, RBAC-restricted questions per role, personal-data
and prompt-injection attempts, and out-of-scope questions. `python3 eval/run_eval.py`
reports:

| Metric | Result |
|---|---|
| Recall@3 (expected doc retrieved) | 14/14 (100%) |
| Citation accuracy (top citation is expected doc) | 14/14 (100%) |
| Refusal accuracy (should-refuse cases refused) | 6/6 (100%) |
| RBAC leakage (restricted doc cited to wrong role) | 0 |

13 unit tests cover RBAC, guardrails, chunking, re-index detection, PII
redaction, and the production prompt. In production, this dataset runs in CI on
every chunking/prompt/model change, plus LLM-as-judge scoring (correctness,
groundedness, relevance, completeness, citations) against human-labeled answers
— with the judge itself spot-checked, because a judge can be wrong too.

## Local demo vs production

| Piece | This demo | Production swap |
|---|---|---|
| Documents | Mock markdown in `data/` | SharePoint / wiki / HR-system connectors, scheduled sync, hash-based re-index |
| Embeddings | Deterministic hashing vectors | Hosted model (e.g. AWS Titan Embeddings) |
| Vector store | In-memory list | Pinecone / pgvector with metadata filters |
| Generation | Extractive, citation-first composer | LLM with the prompt from `build_prompt()` — context is already RBAC-filtered |
| Auth | Role dropdown | SSO (OIDC) claims mapped to roles; service account is view-only, least privilege |
| Writes | None (read-only Q&A) | Ticket/access requests via tools, human approval before any write |
| Observability | Trace panel per answer | Tracing (e.g. LangSmith), unanswered-question queue, adoption metrics |

## When to build this vs use low-code (Copilot Studio / Power Platform)

Low-code first when the workflow is standard Microsoft 365, speed and
governance matter most, and the data already lives in SharePoint. Custom build
when you need control over retrieval quality, access-control semantics,
evaluation, or integrations beyond the Microsoft stack. The honest answer is
usually a hybrid: Copilot Studio as the employee-facing surface, custom
retrieval/evaluation services behind it where the risk justifies it.

## Measuring impact

Deflection rate (questions answered without a ticket), answer acceptance
(thumbs up/down + citation clicks), refusal rate and unanswered-question
themes (which documents are missing), time-to-answer vs manual search, and
repeat-question rate per domain. Pilot with one team, UAT with HR/IT/Legal
document owners, then expand domain by domain — adoption is a rollout problem,
not just a model problem.

## Layout

```
app.py                  demo web UI (stdlib only)
rag/core.py             indexing + query pipelines, guardrails, RBAC, tracing
rag/cli.py              command-line interface
data/                   8 mock policy documents (2 role-restricted)
eval/golden_dataset.jsonl   20 labeled evaluation cases
eval/run_eval.py        Recall@3 / citation / refusal / leakage report
tests/test_rag.py       13 unit tests
INTERVIEW_SCRIPT.md     how to present and demo this project
```
