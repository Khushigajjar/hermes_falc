"""Prepare and record the evidence used in a FALC walkthrough."""

import json
from pathlib import Path
from uuid import uuid4

from validators.falc_checker import check_text


def prepare_source(text, nlp, book, rules):
    # Preserve line breaks for MP8 while removing blank lines and extra spaces.
    cleaned = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
    report = check_text(cleaned, nlp, book, rules)
    guidance = [
        {"rule_id": rule_id, "instruction": rules[rule_id]["llm_instruction_fr"]}
        for rule_id in report["rules_failed"]
        if rules[rule_id].get("llm_instruction_fr")
    ]
    return cleaned, report, guidance


def generation_context(guidance, examples):
    return json.dumps(
        {"rule_guidance": guidance, "validated_examples": examples},
        ensure_ascii=False,
        indent=2,
    )


def save_review(record, directory=Path(".hermes_reviews")):
    """Write one independent record per review."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}.json"
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(path)
    return path
