"""Generate a synthetic business-document corpus and LoRA training data from it.

Needs the teacher model reachable through the usual GRAPHLEX_LLM_* settings (Ollama works).
Writes PDFs to data/syn_*.pdf (gitignored) and training files to lora/data/ (gitignored).
Resumable: documents already generated are skipped.

    python -m lora.gen_data --n 40
"""

import argparse
import json
import random
import re
from pathlib import Path

from fpdf import FPDF

from src.engine import _ANSWER_SYSTEM, _GRADER_SYSTEM, get_llm

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
DOCS = ROOT / "data" / "docs"
EVAL = ROOT.parent / "evals" / "questions.jsonl"

TYPES = {
    "de": ["Rechnung", "Mietvertrag", "Arbeitsvertrag", "Angebot", "Besprechungsprotokoll", "Kündigungsschreiben",
           "Lieferschein", "Versicherungspolice", "Projektbericht", "Datenschutzerklärung", "Wartungsvertrag",
           "Bestellbestätigung", "Mahnung", "Gesellschaftervertrag", "Quartalsbericht"],
    "en": ["invoice", "service agreement", "meeting minutes", "quarterly report", "technical specification",
           "security policy", "onboarding guide", "purchase order"],
}
LANG = {"de": "German", "en": "English"}


def ask(system: str, user: str, temperature: float, max_tokens: int) -> str:
    # Capped tokens: at temperature 0 the model can loop forever on long German text.
    llm = get_llm().bind(temperature=temperature, max_tokens=max_tokens)
    return llm.invoke([("system", system), ("human", user)]).content.strip()


def write_doc(i: int, rng: random.Random) -> tuple[str, str]:
    lang = "de" if rng.random() < 0.6 else "en"
    kind = rng.choice(TYPES[lang])
    parts = rng.choice([1, 1, 1, 4])  # a quarter of the documents run several pages
    text = ""
    for p in range(parts):
        prompt = (
            f"Write {f'part {p + 1} of {parts} of ' if parts > 1 else ''}a realistic {kind} in {LANG[lang]} "
            f"for a fictional German Mittelstand company (invent the name). Use concrete names, dates, amounts and "
            f"reference numbers. Plain text only, no markdown. About 250 words."
            + (" Use numbered sections and continue where the previous part ended." if parts > 1 else "")
        )
        text += ask("You write realistic business documents.", prompt, 0.8, 500) + "\n\n"
    return lang, text


def to_pdf(text: str, path: Path) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    safe = text.replace("€", "EUR").encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, safe)
    pdf.output(str(path))


def questions_for(lang: str, text: str) -> dict:
    style = "formal German (Sie-form)" if lang == "de" else "English"
    raw = ask(
        "You write test questions for a document assistant. Reply with JSON only.",
        f"Document:\n{text[:2500]}\n\nWrite 4 questions the document answers, each with a short correct answer "
        f"in {style}, and 3 plausible questions on the same topic that the document does NOT answer. "
        f'Questions in the document language. JSON: {{"answerable": [{{"q": "...", "a": "..."}}], "unanswerable": ["..."]}}',
        0.2,
        900,
    )
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    return json.loads(m.group(0)) if m else {}


def jaccard(a: str, b: str) -> float:
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / len(x | y) if x | y else 0.0


def chat(system: str, user: str, answer: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    return json.dumps({"messages": msgs}, ensure_ascii=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    n = ap.parse_args().n
    DOCS.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    held_out = [json.loads(line)["question"] for line in EVAL.read_text().splitlines() if line.startswith("{")]

    for i in range(n):
        meta = DOCS / f"{i:03d}.json"
        if meta.exists():
            continue
        lang, text = write_doc(i, rng)
        to_pdf(text, DATA / f"syn_{i:03d}.pdf")
        try:
            qa = questions_for(lang, text)
        except (json.JSONDecodeError, ValueError):
            qa = {}
        meta.write_text(json.dumps({"lang": lang, "text": text, "qa": qa}, ensure_ascii=False))
        print(f"doc {i + 1}/{n} ({lang}, {len(text)} chars)", flush=True)

    docs = [json.loads(p.read_text()) for p in sorted(DOCS.glob("*.json"))]
    grader, tone = [], []
    for k, d in enumerate(docs):
        main_ctx = d["text"][:2500]
        others = [o["text"][:500] for j, o in enumerate(docs) if j != k]
        qa = d["qa"]
        items = [(x["q"], x["a"], "yes") for x in qa.get("answerable", []) if "q" in x and "a" in x]
        items += [(q, None, "no") for q in qa.get("unanswerable", []) if isinstance(q, str)]
        for q, a, label in items:
            if any(jaccard(q, h) >= 0.7 for h in held_out):
                continue
            ctx = [main_ctx] + rng.sample(others, min(2, len(others)))
            rng.shuffle(ctx)
            joined = "\n\n".join(ctx)
            grader.append(chat(_GRADER_SYSTEM, f"<question>{q}</question>\n<context>\n{joined}\n</context>", label))
            if a:
                tone.append(chat(_ANSWER_SYSTEM, f"<context>\n{main_ctx}\n</context>\n<question>{q}</question>", a))

    for name, rows in (("grader", grader), ("tone", tone)):
        rng.shuffle(rows)
        cut = max(1, len(rows) // 10)
        (ROOT / "data" / f"{name}_valid.jsonl").write_text("\n".join(rows[:cut]) + "\n")
        (ROOT / "data" / f"{name}_train.jsonl").write_text("\n".join(rows[cut:]) + "\n")
        print(f"{name}: {len(rows) - cut} train, {cut} valid")


if __name__ == "__main__":
    main()
