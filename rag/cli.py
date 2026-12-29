"""CLI: python3 -m rag.cli ask "How many PTO days do I get?" --role employee"""
import argparse
import json
from pathlib import Path

from .core import ROLES, RagAssistant

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise Policy RAG Assistant (mock data)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--role", default="employee", choices=ROLES)
    ask.add_argument("--domain", default=None, choices=["hr", "it", "legal"])
    ask.add_argument("--trace", action="store_true", help="print retrieval trace")
    ask.add_argument("--prompt", action="store_true", help="print the production LLM prompt")
    sub.add_parser("stats")
    args = parser.parse_args()

    assistant = RagAssistant(DATA)
    if args.cmd == "stats":
        print(json.dumps(assistant.index_stats(), indent=2))
        return
    if args.prompt:
        print(assistant.build_prompt(args.question, role=args.role, domain=args.domain))
        return
    answer = assistant.ask(args.question, role=args.role, domain=args.domain)
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for i, c in enumerate(answer.citations, start=1):
            print(f"  [{i}] {c.title} — {c.source} (updated {c.updated}, v{c.version})")
    if args.trace:
        print("\nTrace:")
        print(json.dumps(answer.trace, indent=2))


if __name__ == "__main__":
    main()
