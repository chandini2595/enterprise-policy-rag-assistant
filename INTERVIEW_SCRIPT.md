# Interview script — Enterprise Policy RAG Assistant

For the SanDisk hiring-manager interview (Jan 8, 2027, Sushma Kothamasu).
Practice out loud, one section at a time. Problem → built → result.

**Honesty rule:** this project uses mock policy documents and runs locally.
Say that plainly if asked — "I built it as a demo with mock documents so I
could show the full pipeline safely; in production the documents would come
from SharePoint/wiki connectors and the embeddings from a hosted model."
That answer builds trust. Never claim it ran on real company data.

---

## 30-second version

> "I built an enterprise policy RAG assistant for HR, IT, and Legal questions.
> Employees ask in natural language and get grounded answers with citations to
> the exact policy document. The part I focused on most is access control:
> documents carry role metadata, and I filter by the user's role *before*
> retrieval, so a restricted Legal procedure can never leak into an employee's
> answer. If retrieval isn't confident, it refuses and routes the person to
> the right team instead of hallucinating. I validated it with a golden
> dataset — recall, citation accuracy, refusal accuracy, and zero RBAC leakage."

## 2-minute version (problem → built → result)

> "**Problem.** Employees repeatedly ask the same HR, IT, and Legal questions
> and search across wikis and portals for answers. A plain chatbot is risky
> here — it can hallucinate policy, and worse, it can surface restricted
> documents to people who shouldn't see them.
>
> **What I built.** Two pipelines. The indexing pipeline parses documents with
> metadata — domain, allowed roles, source, version — then does recursive
> chunking, paragraph first, then sentences, with overlap, and embeds each
> chunk with its metadata attached. The query pipeline runs guardrails first,
> then applies the RBAC metadata filter *before* retrieval, then hybrid
> search — BM25 for exact terms like NDA, vector search for paraphrases like
> 'time off' versus PTO — fused and reranked. The answer is composed only
> from retrieved chunks, with citations. Below a confidence threshold, it
> refuses and routes to HR, IT, or Legal.
>
> **Result.** On a 20-case golden dataset: 100% recall, 100% citation
> accuracy, 100% refusal accuracy on restricted and out-of-scope questions,
> and zero access-control leakage, plus 13 unit tests. Every answer also
> produces a trace — what was retrieved, the scores, the decision — so it's
> debuggable and auditable."

## Demo flow (3 minutes, `python3 app.py`)

1. **Employee, PTO question** — "How many PTO days do full-time employees
   accrue?" → grounded answer, citation [1] PTO and Leave Policy. Point at
   the trace: chunks visible to role vs total, BM25 + vector scores.
2. **Employee, restricted question** — "How does the Legal team triage
   contract review requests by risk tier?" → refused. "The document exists,
   but this role can't see it, and it was filtered out before retrieval — it
   never entered ranking or the prompt."
3. **Switch role to legal_admin, same question** → answered with citation.
   "Same question, different role, different result — that's the metadata
   filter working."
4. **Personal data** — "What is Priya's PTO balance?" → refused, routed to
   the HR system. "Personal records aren't policy content. The assistant
   explains policy; the HR system owns personal data."

## Likely questions and short answers

**Why RAG instead of fine-tuning?**
Policies change often, answers need citations, and access control is
per-document. Fine-tuning teaches style and behavior, not updatable facts —
and you can't un-train a restricted document out of a model.

**Why hybrid search, not just vectors?**
Keyword search wins on exact terms — NDA, SharePoint, error codes. Vector
search wins on paraphrases. Enterprise questions have both, so I fuse BM25
and vector results with reciprocal rank fusion, then rerank.

**How do you prevent hallucinations?**
Three layers: ground answers only in retrieved chunks with citations; refuse
below a confidence threshold instead of guessing; evaluate continuously
against a golden dataset, including refusal cases.

**Why filter before retrieval instead of after?**
If a restricted chunk is retrieved and then removed, it has already
influenced ranking and might reach the LLM prompt. Filtering first means it
never exists as far as that user's query is concerned.

**How did you choose chunk size?**
Tradeoff: large chunks keep context but dilute retrieval; small chunks are
precise but lose meaning. I used recursive chunking — paragraphs, then
sentences — with overlap, and tuned size against the golden dataset rather
than guessing.

**What happens when a document changes?**
Each document has a content hash and version. On sync, only changed documents
are re-chunked and re-embedded; stale chunks are replaced, so answers cite
the current version.

**How would this work with SharePoint / Copilot Studio?**
If the workflow is standard Microsoft 365 and speed/governance matter most,
Copilot Studio first — the data already lives in SharePoint. Custom build
when retrieval quality, access semantics, evaluation, or non-Microsoft
integrations need control. Often hybrid: Copilot as the surface, custom
retrieval and evaluation behind it.

**How would you measure success?**
Deflection rate, answer acceptance and citation clicks, refusal and
unanswered-question themes, time-to-answer versus manual search, and
repeat-question rate. Pilot with one team, UAT with document owners, expand
domain by domain.

**What are the limitations?**
Honest ones: the demo uses mock documents and local stand-ins for embeddings
and generation, so paraphrase handling is weaker than a hosted embedding
model; the confidence threshold needs recalibration on real query logs; and
read-only Q&A is the safe first step — write actions like access requests
need tool calling with human approval.

**What would you build next?**
SSO role mapping, SharePoint/wiki connectors with scheduled sync, an
unanswered-question queue so document owners see what's missing, feedback
buttons feeding the golden dataset, and then approved write workflows —
raise an access ticket from the answer, with manager approval.

## One-line closers

- "Access control first, grounded answers second, refusal instead of a guess third."
- "The evaluation set is part of the product, not an afterthought."
- "I'd rather the assistant say 'I don't know, here's who to ask' than invent policy."
