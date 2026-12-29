"""
Golden-dataset evaluation. Run: python3 eval/run_eval.py

Metrics (the ones to name in the interview):
  Recall@3          expected document appears in retrieved citations
  Citation accuracy answered questions whose top citation is the expected doc
  Refusal accuracy  should-refuse questions that were refused (incl. RBAC)
  RBAC leakage      restricted docs cited for a role that cannot see them (must be 0)

In production this same dataset runs in CI on every prompt/chunking/model
change, plus LLM-as-judge scoring for correctness, groundedness, relevance,
completeness, and citation quality against human-labeled expected answers.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.core import RagAssistant  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    assistant = RagAssistant(ROOT / "data")
    cases = [json.loads(line) for line in (ROOT / "eval/golden_dataset.jsonl").read_text().splitlines() if line.strip()]
    restricted = {d.doc_id: d.allowed_roles for d in assistant.documents}

    recall_hits = citation_hits = answerable = refusal_hits = should_refuse = leakage = 0
    failures = []
    for case in cases:
        answer = assistant.ask(case["question"], role=case["role"])
        cited = [c.doc_id for c in answer.citations]
        leakage += sum(1 for doc in cited if case["role"] not in restricted[doc])
        if case["expect_answer"]:
            answerable += 1
            if case["expect_doc"] in cited:
                recall_hits += 1
            else:
                failures.append((case, cited))
            if cited and cited[0] == case["expect_doc"]:
                citation_hits += 1
        else:
            should_refuse += 1
            if not answer.answered:
                refusal_hits += 1
            else:
                failures.append((case, cited))

    def pct(n, d):
        return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "n/a"

    print(f"Golden dataset: {len(cases)} cases")
    print(f"  Recall@3:          {pct(recall_hits, answerable)}")
    print(f"  Citation accuracy: {pct(citation_hits, answerable)}")
    print(f"  Refusal accuracy:  {pct(refusal_hits, should_refuse)}")
    print(f"  RBAC leakage:      {leakage}  (must be 0)")
    for case, cited in failures:
        print(f"  FAIL [{case['role']}] {case['question']!r} expected "
              f"{case['expect_doc'] or 'refusal'}, cited {cited or 'nothing'}")
    ok = not failures and leakage == 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
