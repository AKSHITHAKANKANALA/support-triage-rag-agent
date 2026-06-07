"""
main.py
Entry point for the HackerRank Orchestrate support triage agent.
Uses Groq (free tier, no credit card).

Usage:
    python main.py --build_index
    python main.py --run
    python main.py --run --limit 5
    python main.py --interactive
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

import logger as log
from agent import process_ticket
from retriever import Retriever


OUTPUT_COLUMNS = [
    "issue", "subject", "company",
    "status", "product_area", "response", "justification", "request_type"
]


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def git_branch() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                           capture_output=True, text=True, timeout=5,
                           cwd=str(repo_root()))
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def onboarding_if_needed() -> None:
    root = str(repo_root())
    if log.has_agreement(root):
        log.log_session_start(root, branch=git_branch())
        return

    print()
    print("=" * 70)
    print("Welcome to HackerRank Orchestrate.")
    print("=" * 70)
    print(f"System time:    {log.now_iso()}")
    print(f"Time remaining: {log.time_remaining_str()} until 2026-05-02 11:00 IST")
    print(f"Results:        May 15, 2026, 12:00 PM IST")
    print()
    print("Ground rules:")
    print("  1. Solo challenge - you must be the author.")
    print("  2. AI tools allowed; the deliverable is what your agent does.")
    print("  3. Keep the entry point at code/main.py.")
    print("  4. Never commit secrets; use env vars.")
    print("  5. Every conversation turn is logged to log.txt automatically.")
    print("  6. Submit on the HackerRank Community Platform.")
    print()
    while True:
        ans = input("Type 'I agree' to continue: ").strip()
        if ans.lower() == "i agree":
            break
        print("Please type 'I agree' to proceed.")
    log.log_onboarding(root)
    log.log_session_start(root, branch=git_branch())
    print("\nAgreement recorded. You're set.\n")


def build_index_step(data_dir: Path, index_dir: Path) -> None:
    from indexer import load_corpus, build_index
    import faiss
    import json
    import pickle

    records = load_corpus(data_dir)
    if not records:
        print("ERROR: no docs found in", data_dir)
        sys.exit(1)
    index, model_name = build_index(records)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    with open(index_dir / "records.pkl", "wb") as f:
        pickle.dump(records, f)
    with open(index_dir / "meta.json", "w") as f:
        json.dump({"model": model_name, "n_chunks": len(records)}, f)
    print(f"Saved index to {index_dir}")


def run_batch(input_csv: Path, output_csv: Path, index_dir: Path,
              limit: Optional[int]) -> None:
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY env var not set.")
        print('Run: $env:GROQ_API_KEY="gsk_..."   (PowerShell)')
        print("Get a free key: https://console.groq.com/keys")
        sys.exit(1)

    retriever = Retriever(str(index_dir))

    df = pd.read_csv(input_csv)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    if "issue" not in df.columns:
        print(f"ERROR: input CSV missing 'issue' column. Got: {list(df.columns)}")
        sys.exit(1)
    df["subject"] = df.get("subject", "").fillna("")
    df["company"] = df.get("company", "").fillna("")

    if limit:
        df = df.head(limit)

    print(f"Processing {len(df)} tickets...")
    rows = []
    root = str(repo_root())
    for i, row in df.iterrows():
        issue = str(row["issue"] or "")
        subject = str(row["subject"] or "")
        provided = str(row["company"] or "")
        try:
            out = process_ticket(retriever, issue, subject, provided)
        except Exception as e:
            print(f"  ticket {i}: ERROR {e}")
            out = {
                "status": "escalated",
                "product_area": "",
                "response": "Escalate to a human",
                "justification": f"Agent error: {e}",
                "request_type": "product_issue",
            }

        full_row = {
            "issue": issue,
            "subject": subject,
            "company": provided,
            "status": out["status"],
            "product_area": out["product_area"],
            "response": out["response"],
            "justification": out["justification"],
            "request_type": out["request_type"],
        }
        rows.append(full_row)

        log.log_turn(
            title=f"Ticket {i}: {(subject or issue)[:60]}",
            user_prompt=f"issue: {issue}\nsubject: {subject}\ncompany: {provided}",
            response_summary=(
                f"status={out['status']}, product_area={out['product_area']}, "
                f"request_type={out['request_type']}. "
                f"Justification: {out['justification']}"
            ),
            actions=[f"wrote row {i} to {output_csv.name}"],
            repo_root=root,
            branch=git_branch(),
        )
        print(f"  [{i+1}/{len(df)}] {out['status']:9} | {out['request_type']:18} | {(subject or issue)[:50]}")
        import time; time.sleep(5)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(output_csv, index=False)
    print(f"\nWrote {len(rows)} rows to {output_csv}")


def run_interactive(index_dir: Path) -> None:
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY env var not set.")
        sys.exit(1)
    retriever = Retriever(str(index_dir))
    print("\nInteractive mode. Ctrl+C to exit.\n")
    root = str(repo_root())
    while True:
        try:
            subject = input("Subject (optional): ").strip()
            issue = input("Ticket: ").strip()
            company = input("Company (HackerRank/Claude/Visa/blank): ").strip()
            if not issue:
                continue
            out = process_ticket(retriever, issue, subject, company)
            print("\n--- RESULT ---")
            for k, v in out.items():
                print(f"  {k}: {v}")
            print()
            log.log_turn(
                title=f"interactive: {(subject or issue)[:60]}",
                user_prompt=f"issue: {issue}\nsubject: {subject}\ncompany: {company}",
                response_summary=str(out),
                actions=["interactive run"],
                repo_root=root,
                branch=git_branch(),
            )
        except (KeyboardInterrupt, EOFError):
            print("\nbye.")
            break


def main():
    p = argparse.ArgumentParser(description="Support triage agent (Groq)")
    p.add_argument("--build_index", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--input", type=str, default=None)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--index_dir", type=str, default=None)
    args = p.parse_args()

    onboarding_if_needed()

    code_dir = Path(__file__).resolve().parent
    root = repo_root()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else (root / "data")
    index_dir = Path(args.index_dir).resolve() if args.index_dir else (code_dir / "index")
    input_csv = (Path(args.input).resolve() if args.input
                 else (root / "support_tickets" / "support_tickets.csv"))
    output_csv = (Path(args.output).resolve() if args.output
                  else (root / "support_tickets" / "output.csv"))

    if args.build_index:
        build_index_step(data_dir, index_dir)
        return
    if args.interactive:
        run_interactive(index_dir)
        return
    if args.run:
        run_batch(input_csv, output_csv, index_dir, args.limit)
        return

    p.print_help()


if __name__ == "__main__":
    main()
