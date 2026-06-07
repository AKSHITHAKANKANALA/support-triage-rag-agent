"""
agent.py
Core triage pipeline. Uses Groq (free tier, no credit card).
"""
import json
import os
import time
from typing import Dict, List, Tuple

from groq import Groq

from retriever import Retriever


# llama-3.3-70b is high quality and free on Groq's free tier.
# llama-3.1-8b-instant is faster and lighter — good fallback if 70b rate-limits.
MODEL_NAME = "llama-3.1-8b-instant"

ALLOWED_STATUS = {"replied", "escalated"}
ALLOWED_REQUEST_TYPE = {"product_issue", "feature_request", "bug", "invalid"}

ESCALATION_KEYWORDS = [
    "fraud", "stolen", "hacked", "unauthorized", "compromised",
    "data breach", "leaked", "lawsuit", "legal action", "sue ", "sued",
    "lawyer", "attorney", "harassment", "abuse", "threat",
    "site is down", "platform is down", "outage", "none of the pages",
    "chargeback", "dispute charge", "refund my money",
]


_client_cache = None


def get_client():
    global _client_cache
    if _client_cache is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set GROQ_API_KEY env var. Get a free key at "
                "https://console.groq.com/keys"
            )
        _client_cache = Groq(api_key=api_key)
    return _client_cache


def llm_call(system: str, user: str, max_tokens: int = 1024,
             temperature: float = 0.0) -> str:
    """Single Groq call with retries on rate-limit / transient errors."""
    client = get_client()
    last_err = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if "rate" in msg or "429" in msg:
                # Backoff for rate-limit
                wait = 5 * (attempt + 1)
                print(f"    rate-limited, waiting {wait}s...")
                time.sleep(wait)
            elif attempt == 0:
                time.sleep(2)
            else:
                break
    raise last_err


# ---------- Step 1: Triage gates ----------

def is_pleasantry(issue: str) -> bool:
    t = (issue or "").lower().strip()
    if len(t) < 50 and any(w in t for w in
                            ["thank", "thanks", "thx", "appreciate it",
                             "hello", "hi there", "good morning", "good evening"]):
        return True
    return False


def detect_off_topic(issue: str, subject: str) -> bool:
    t = f"{subject} {issue}".lower()
    off_topic = ["actor in", "movie", "song", "lyrics", "weather",
                  "capital of", "who won", "recipe for"]
    return any(p in t for p in off_topic) and len(issue) < 200


def keyword_escalate(issue: str, subject: str) -> Tuple[bool, str]:
    text = f"{subject} {issue}".lower()
    for kw in ESCALATION_KEYWORDS:
        if kw in text:
            return True, f"high-risk keyword: '{kw}'"
    return False, ""


# ---------- Step 2: Company classifier ----------

def classify_company(issue: str, subject: str, provided: str) -> str:
    if provided and provided.strip().lower() not in {"none", "", "nan"}:
        cleaned = provided.strip()
        for canonical in ["HackerRank", "Claude", "Visa"]:
            if canonical.lower() == cleaned.lower():
                return canonical
        return cleaned

    text = f"{subject} {issue}".lower()
    if any(k in text for k in ["hackerrank", "hacker rank", "assessment",
                                "candidate test", "coding challenge",
                                "test invite"]):
        return "HackerRank"
    if any(k in text for k in ["claude.ai", "claude conversation", "claude project",
                                "anthropic", "claude account"]):
        return "Claude"
    if any(k in text for k in ["visa card", "visa traveller", "visa traveler",
                                "visa cheque", "atm", "credit card visa"]):
        return "Visa"

    system = (
        "Classify a support ticket into one of: HackerRank, Claude, Visa, None.\n"
        "- HackerRank: coding assessments, candidate testing, hiring platform.\n"
        "- Claude: Claude.ai or Anthropic AI assistant; conversations, plans.\n"
        "- Visa: Visa cards, traveler's cheques, payments.\n"
        "- None: greeting, off-topic, unrelated trivia.\n"
        "Respond with the label only, no other text."
    )
    user = f"Subject: {subject}\nIssue: {issue}\nLabel:"
    out = llm_call(system, user, max_tokens=10).strip()
    out = out.split()[0] if out else "None"
    out = out.strip(".,;:'\"")
    if out not in {"HackerRank", "Claude", "Visa", "None"}:
        out = "None"
    return out


# ---------- Step 3: Grounded reply ----------

GROUNDED_SYSTEM_TPL = """You are a support triage agent for {company}.

Use ONLY the provided documentation context to answer. Never invent policies, prices, contact numbers, or steps. If the context does not contain the answer, you MUST escalate.

DECISION RULES:
1. If the context fully answers the user's question, write a clear, friendly, grounded response and set status="replied".
2. If the context does not answer, OR the issue involves fraud/security/account compromise/billing disputes/legal threats, set status="escalated" with response="Escalate to a human".
3. Be concise. Use plain language. No marketing fluff.

OUTPUT (strict JSON, no markdown, no commentary, no code fences):
{{
  "response": "user-facing reply or 'Escalate to a human'",
  "status": "replied" or "escalated",
  "product_area": "short snake_case category (e.g. screen, community, privacy, billing, travel_support, general_support, conversation_management, account_management)",
  "request_type": "product_issue" or "feature_request" or "bug" or "invalid",
  "justification": "1-2 sentence explanation of the decision"
}}
"""


def generate_grounded(issue: str, subject: str, company: str,
                      chunks: List[Dict]) -> Dict:
    if not chunks:
        return {
            "response": "Escalate to a human",
            "status": "escalated",
            "product_area": "general",
            "request_type": "product_issue",
            "justification": "No relevant documentation found in the support corpus.",
        }

    context = "\n\n".join([
        f"[Doc {i+1} | {c['source']} | score={c['score']:.2f}]\n{c['text'][:1200]}"
        for i, c in enumerate(chunks)
    ])

    system = GROUNDED_SYSTEM_TPL.format(company=company)
    user = (f"TICKET SUBJECT: {subject}\n"
            f"TICKET BODY: {issue}\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Respond with the JSON object only.")

    raw = llm_call(system, user, max_tokens=1500, temperature=0.0)

    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    # Try to extract first {...} block if model added prose
    if not raw.startswith("{"):
        first = raw.find("{")
        last = raw.rfind("}")
        if first >= 0 and last > first:
            raw = raw[first:last+1]

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "response": "Escalate to a human",
            "status": "escalated",
            "product_area": "general",
            "request_type": "product_issue",
            "justification": "Agent produced unparseable output; routed to human.",
        }

    status = str(data.get("status", "escalated")).lower()
    if status not in ALLOWED_STATUS:
        status = "escalated"
    request_type = str(data.get("request_type", "product_issue")).lower()
    if request_type not in ALLOWED_REQUEST_TYPE:
        request_type = "product_issue"

    return {
        "response": data.get("response", "Escalate to a human"),
        "status": status,
        "product_area": data.get("product_area", "general"),
        "request_type": request_type,
        "justification": data.get("justification", ""),
    }


# ---------- The full pipeline ----------

def process_ticket(retriever: Retriever, issue: str, subject: str,
                   provided_company: str) -> Dict:
    """Run the full triage pipeline. Returns the 5 required output fields."""

    if is_pleasantry(issue):
        text = (issue or "").lower()
        resp = "Happy to help" if "thank" in text else "Hello! How can I help you today?"
        return {
            "status": "replied",
            "product_area": "",
            "response": resp,
            "justification": "Greeting or acknowledgment; no support action required.",
            "request_type": "invalid",
        }

    if detect_off_topic(issue, subject):
        return {
            "status": "replied",
            "product_area": "conversation_management",
            "response": "I am sorry, this is out of scope from my capabilities",
            "justification": "Question is outside the supported product domains (HackerRank, Claude, Visa).",
            "request_type": "invalid",
        }

    esc, reason = keyword_escalate(issue, subject)
    if esc:
        rt = "bug" if any(w in reason for w in ["down", "outage"]) else "product_issue"
        return {
            "status": "escalated",
            "product_area": "",
            "response": "Escalate to a human",
            "justification": reason,
            "request_type": rt,
        }

    company = classify_company(issue, subject, provided_company)

    if company == "None":
        return {
            "status": "replied",
            "product_area": "conversation_management",
            "response": "I am sorry, this is out of scope from my capabilities",
            "justification": "Cannot map ticket to any supported product area.",
            "request_type": "invalid",
        }

    query = f"{subject}\n{issue}".strip()
    chunks = retriever.search(query, k=3, company=company)
    top = chunks[0]["score"] if chunks else 0.0

    if not chunks or top < 0.25:
        return {
            "status": "escalated",
            "product_area": "general",
            "response": "Escalate to a human",
            "justification": f"No sufficiently relevant documentation found (top score={top:.2f}).",
            "request_type": "product_issue",
        }

    out = generate_grounded(issue, subject, company, chunks)
    return out
