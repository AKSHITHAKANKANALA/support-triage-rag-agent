# Support Triage Agent

Terminal-based agent that triages support tickets across HackerRank, Claude, and Visa
using a RAG pipeline grounded in the corpus shipped in `../data/`.

## Architecture

```
ticket  ─►  pleasantry filter (greeting/thanks)             ─► replied (invalid)
        ─►  off-topic filter (trivia, unrelated)            ─► replied (invalid, out of scope)
        ─►  hard escalation keywords (fraud, outage, ...)   ─► escalated
        ─►  classify_company (use 'company' col, then kw, then LLM)
        ─►  retrieve top-5 chunks, FAISS, company-filtered
        ─►  retrieval-confidence guard (top score < 0.25)   ─► escalated
        ─►  grounded_response (Claude Haiku, JSON output)   ─► replied | escalated
```

## Setup

```bash
# from repo root
cd code
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# Set API key (Windows PowerShell)
$env:ANTHROPIC_API_KEY = "sk-ant-..."
# macOS/Linux:
# export ANTHROPIC_API_KEY=sk-ant-...
```

## Run

```bash
# 1. Build the index (one-time, ~2-5 min)
python main.py --build_index

# 2. Sanity-check on first 5 tickets
python main.py --run --limit 5

# 3. Full run (writes ../support_tickets/output.csv)
python main.py --run

# Interactive single-ticket testing
python main.py --interactive
```

First run triggers the AGENTS.md onboarding flow (type `I agree`).
Subsequent runs skip onboarding because the agreement is recorded
in `~/hackerrank_orchestrate/log.txt`.

## Files

- `main.py` — CLI entry point; AGENTS.md onboarding + per-turn logging
- `agent.py` — pipeline (gates, classifier, grounded response)
- `retriever.py` — FAISS-backed semantic retrieval, company-filtered
- `indexer.py` — chunks the corpus and builds the FAISS index
- `logger.py` — implements `~/hackerrank_orchestrate/log.txt` per AGENTS.md §2/§5
- `requirements.txt` — Python dependencies

## Output schema

Writes `../support_tickets/output.csv` with columns:

```
issue, subject, company, status, product_area, response, justification, request_type
```

- `status` ∈ {`replied`, `escalated`}
- `request_type` ∈ {`product_issue`, `feature_request`, `bug`, `invalid`}

## Design notes for the AI Judge interview

1. **Cheap-to-expensive triage.** Keyword and pleasantry filters fire before
   any LLM call. Saves cost and reduces latency on trivial tickets.
2. **Per-company retrieval filter.** Chunks are tagged at index time with the
   company derived from the file path; the retriever filters at query time so
   we don't pull Visa docs into a HackerRank ticket.
3. **Three escalation gates.** (a) hard keyword rules (fraud, outage, lawsuit),
   (b) retrieval-confidence guard (cosine < 0.25), (c) the LLM is instructed
   to output `status="escalated"` if context is insufficient.
4. **Grounded generation.** System prompt forbids outside knowledge and
   requires strict JSON. Coercion validates `status` and `request_type`
   against the allowed values from `problem_statement.md`.
5. **Always populate `justification`.** Every decision is auditable.
6. **Deterministic.** `temperature=0.0` everywhere. Seeded chunking.
