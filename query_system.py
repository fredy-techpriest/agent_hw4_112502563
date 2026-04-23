"""Minimal KG query template for Assignment 4.

Keep these APIs unchanged for auto-test:
- generate_text(messages, max_new_tokens=220)
- get_relevant_articles(question)
- generate_answer(question, rule_results)

Keep Rule fields aligned with build_kg output:
rule_id, type, action, result, art_ref, reg_name
"""

import os
import re
from typing import Any

from neo4j import GraphDatabase
from dotenv import load_dotenv

from llm_loader import load_local_llm, get_tokenizer, get_raw_pipeline


# ========== 0) Initialization ==========
load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (
    os.getenv("NEO4J_USER", "neo4j"),
    os.getenv("NEO4J_PASSWORD", "password"),
)

# Avoid local proxy settings interfering with model/Neo4j access.
for key in ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    if key in os.environ:
        del os.environ[key]


try:
    driver = GraphDatabase.driver(URI, auth=AUTH)
    driver.verify_connectivity()
except Exception as e:
    print(f"⚠️ Neo4j connection warning: {e}")
    driver = None


# ========== 1) Public API (query flow order) ==========
# Order: extract_entities -> build_typed_cypher -> get_relevant_articles -> generate_answer

def generate_text(messages: list[dict[str, str]], max_new_tokens: int = 220) -> str:
    """
    Call local HF model via chat template + raw pipeline.

    Interface:
    - Input:
      - messages: list[dict[str, str]] (chat messages with role/content)
      - max_new_tokens: int
    - Output:
      - str (model generated text, no JSON guarantee)
    """
    tok = get_tokenizer()
    pipe = get_raw_pipeline()
    if tok is None or pipe is None:
        load_local_llm()
        tok = get_tokenizer()
        pipe = get_raw_pipeline()
    prompt = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    return pipe(prompt, max_new_tokens=max_new_tokens)[0]["generated_text"].strip()


def extract_entities(question: str) -> dict[str, Any]:
    """Parse question into retrieval hints used by typed and broad search."""
    q = question.lower().strip()

    term_map: dict[str, list[str]] = {
        "exam": ["exam", "invigilator", "cheating", "electronic", "late", "leave room", "question paper", "id"],
        "fee": ["fee", "cost", "ntd", "replace", "replacement", "easycard", "mifare", "student id"],
        "graduation": ["graduation", "graduate", "credits", "undergraduate", "pe", "physical education"],
        "grading": ["passing score", "pass", "points", "master", "phd", "graduate"],
        "duration": ["duration", "years", "extension", "semester", "leave of absence", "working days"],
        "discipline": ["penalty", "deduction", "zero score", "disciplinary", "threatens", "misconduct"],
        "dismissal": ["dismissed", "expelled", "failing more than half"],
        "makeup": ["make-up", "makeup", "failed semester grade"],
    }

    aspect = "general"
    if any(k in q for k in ["penalty", "deduction", "zero score", "disciplinary"]):
        aspect = "penalty"
    elif any(k in q for k in ["how many", "minutes", "days", "years", "credits", "score", "fee"]):
        aspect = "numeric"
    elif any(k in q for k in ["can i", "is a student allowed", "allowed", "can a student"]):
        aspect = "permission"

    question_type = "general"
    if q.startswith("how") or "how many" in q:
        question_type = "quantity"
    elif q.startswith("what"):
        question_type = "fact"
    elif q.startswith("can") or q.startswith("is"):
        question_type = "yesno"

    subject_terms: list[str] = []
    for words in term_map.values():
        for w in words:
            if w in q and w not in subject_terms:
                subject_terms.append(w)

    numbers = re.findall(r"\d+", q)
    for n in numbers:
        subject_terms.append(n)

    if not subject_terms:
        subject_terms = [w for w in re.findall(
            r"[a-z]+", q) if len(w) >= 4][:6]

    return {
        "question_type": question_type,
        "subject_terms": subject_terms,
        "aspect": aspect,
    }


def build_typed_cypher(entities: dict[str, Any]) -> tuple[str, str]:
    """Build typed and broad retrieval queries returning required rule fields + score."""
    cypher_typed = """
	MATCH (a:Article)-[:CONTAINS_RULE]->(r:Rule)
	WHERE (
		size($subject_terms) = 0
		OR any(t IN $subject_terms WHERE
			toLower(r.action) CONTAINS t
			OR toLower(r.result) CONTAINS t
			OR toLower(r.reg_name) CONTAINS t
			OR toLower(a.content) CONTAINS t
		)
	)
	WITH r,
		 reduce(s = 0.0, t IN $subject_terms |
			s
			+ CASE WHEN toLower(r.action) CONTAINS t THEN 2.0 ELSE 0.0 END
			+ CASE WHEN toLower(r.result) CONTAINS t THEN 1.8 ELSE 0.0 END
			+ CASE WHEN toLower(r.reg_name) CONTAINS t THEN 1.2 ELSE 0.0 END
		 )
		 + CASE
			 WHEN $aspect = 'penalty' AND (
				toLower(r.type) CONTAINS 'penalty'
				OR toLower(r.result) CONTAINS 'deduction'
				OR toLower(r.result) CONTAINS 'zero score'
			 ) THEN 2.0
			 WHEN $aspect = 'numeric' AND r.result =~ '.*[0-9].*' THEN 1.5
			 WHEN $aspect = 'permission' AND (
				toLower(r.result) CONTAINS 'not allowed'
				OR toLower(r.result) CONTAINS 'cannot'
				OR toLower(r.result) CONTAINS 'must'
			 ) THEN 1.5
			 ELSE 0.0
		   END AS score
	RETURN r.rule_id AS rule_id,
		   r.type AS type,
		   r.action AS action,
		   r.result AS result,
		   r.art_ref AS art_ref,
		   r.reg_name AS reg_name,
		   score
	ORDER BY score DESC
	LIMIT 20
	"""

    cypher_broad = """
	CALL db.index.fulltext.queryNodes('rule_idx', $query_text) YIELD node, score
	WITH node, score
	WHERE node:Rule
	RETURN node.rule_id AS rule_id,
		   node.type AS type,
		   node.action AS action,
		   node.result AS result,
		   node.art_ref AS art_ref,
		   node.reg_name AS reg_name,
		   score
	ORDER BY score DESC
	LIMIT 20
	"""

    return cypher_typed, cypher_broad


def get_relevant_articles(question: str) -> list[dict[str, Any]]:
    """Run typed + broad retrieval, then merge and deduplicate by rule identity."""
    if driver is None:
        return []

    entities = extract_entities(question)
    typed_q, broad_q = build_typed_cypher(entities)

    terms = [str(t).lower().strip()
             for t in entities.get("subject_terms", []) if str(t).strip()]
    query_text = " ".join(terms) if terms else question
    params = {
        "subject_terms": terms,
        "aspect": str(entities.get("aspect", "general")),
        "query_text": query_text,
    }

    rows: list[dict[str, Any]] = []
    with driver.session() as session:
        try:
            rows.extend([dict(r) for r in session.run(typed_q, **params)])
        except Exception:
            pass

        try:
            rows.extend([dict(r) for r in session.run(broad_q, **params)])
        except Exception:
            pass

    # Last-chance fallback if index queries return nothing.
    if not rows:
        with driver.session() as session:
            fallback_q = """
			MATCH (r:Rule)
			WHERE any(t IN $subject_terms WHERE
				toLower(r.action) CONTAINS t
				OR toLower(r.result) CONTAINS t
				OR toLower(r.reg_name) CONTAINS t
			)
			RETURN r.rule_id AS rule_id,
			       r.type AS type,
			       r.action AS action,
			       r.result AS result,
			       r.art_ref AS art_ref,
			       r.reg_name AS reg_name,
			       0.2 AS score
			LIMIT 20
			"""
            rows.extend([dict(r) for r in session.run(
                fallback_q, subject_terms=terms or [question.lower()])])

    merged: dict[str, dict[str, Any]] = {}
    for row in rows:
        rule_id = str(row.get("rule_id") or "").strip()
        if not rule_id:
            rule_id = "|".join(
                [
                    str(row.get("reg_name", "")).strip().lower(),
                    str(row.get("art_ref", "")).strip().lower(),
                    str(row.get("action", "")).strip().lower(),
                    str(row.get("result", "")).strip().lower(),
                ]
            )

        score = float(row.get("score") or 0.0)
        existing = merged.get(rule_id)
        if existing is None or float(existing.get("score") or 0.0) < score:
            merged[rule_id] = {
                "rule_id": row.get("rule_id") or rule_id,
                "type": row.get("type", "general"),
                "action": row.get("action", ""),
                "result": row.get("result", ""),
                "art_ref": row.get("art_ref", ""),
                "reg_name": row.get("reg_name", ""),
                "score": score,
            }

    final_rows = sorted(merged.values(), key=lambda x: float(
        x.get("score", 0.0)), reverse=True)
    return final_rows[:8]


def generate_answer(question: str, rule_results: list[dict[str, Any]]) -> str:
    """Generate answer grounded only in retrieved rules."""
    if not rule_results:
        return "Insufficient rule evidence to answer this question."

    evidence_lines = []
    for r in rule_results[:6]:
        evidence_lines.append(
            f"- [{r.get('reg_name', 'Unknown')} | {r.get('art_ref', 'N/A')}] "
            f"Action: {r.get('action', '')} | Result: {r.get('result', '')}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a regulation QA assistant. "
                "Answer only from provided evidence. "
                "If evidence is insufficient, say exactly: Insufficient rule evidence to answer this question."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                "Evidence:\n"
                + "\n".join(evidence_lines)
            ),
        },
    ]

    try:
        ans = generate_text(messages, max_new_tokens=180).strip()
        if not ans:
            return "Insufficient rule evidence to answer this question."
        return ans
    except Exception:
        return "Insufficient rule evidence to answer this question."


def main() -> None:
    """Interactive CLI (provided scaffold)."""
    if driver is None:
        return

    load_local_llm()

    print("=" * 50)
    print("🎓 NCU Regulation Assistant (Template)")
    print("=" * 50)
    print("💡 Try: 'What is the penalty for forgetting student ID?'")
    print("👉 Type 'exit' to quit.\n")

    while True:
        try:
            user_q = input("\nUser: ").strip()
            if not user_q:
                continue
            if user_q.lower() in {"exit", "quit"}:
                print("👋 Bye!")
                break

            results = get_relevant_articles(user_q)
            answer = generate_answer(user_q, results)
            print(f"Bot: {answer}")

        except KeyboardInterrupt:
            print("\n👋 Bye!")
            break
        except NotImplementedError as e:
            print(f"⚠️ {e}")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

    driver.close()


if __name__ == "__main__":
    main()
