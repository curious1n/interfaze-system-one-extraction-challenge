"""Exact official JigsawStack/sob prompts and chat message builders."""

from __future__ import annotations

import json
from typing import Any

# Verbatim from github.com/JigsawStack/sob/blob/main/sob/common/prompts.py
SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "Return a valid JSON object that strictly follows the given JSON schema. "
    "Do not output anything except the JSON object.\n\n"
    "Rules:\n"
    "- No explanations: Do not include reasoning, analysis, or any sentences outside the JSON.\n"
    "- No markdown: Do not wrap the JSON in code blocks or add formatting like ``` or 'json'.\n"
    "- No extra text: Do not add prefixes or suffixes such as 'Answer:' or 'Output:'.\n"
    "- Follow the schema exactly: Use only the keys defined in the schema and ensure correct data types.\n"
    "- Include all required fields: Every field listed as required in the schema must appear in the JSON.\n"
    "- If unknown, return null: If the context does not contain the answer, set the field value to null instead of guessing."
)

VLLM_USER_SUFFIX = "\n\nReturn ONLY the JSON object.\n\n"


def parse_schema(schema: dict[str, Any] | str) -> dict[str, Any]:
    """Parse a JSON schema string or return dict as-is."""
    if isinstance(schema, str):
        parsed = json.loads(schema)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON schema to deserialize to a dict.")
        return parsed
    if not isinstance(schema, dict):
        raise TypeError(f"Expected dict or str for schema, got {type(schema).__name__}")
    return schema


def format_user_prompt(
    context: str,
    question: str,
    schema: dict[str, Any] | str,
    include_vllm_suffix: bool = True,
) -> str:
    """Format the official SOB user prompt (matching sob/providers/vllm.py by default)."""
    schema_obj = parse_schema(schema)
    schema_json = json.dumps(schema_obj, indent=2)
    prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Respond with JSON matching this schema:\n{schema_json}"
    )
    if include_vllm_suffix:
        prompt += VLLM_USER_SUFFIX
    return prompt


def build_messages(
    record: dict[str, Any],
    include_vllm_suffix: bool = True,
) -> list[dict[str, str]]:
    """Build OpenAI Chat Completions messages for an interfaze-ai/sob record."""
    user_content = format_user_prompt(
        context=record["context"],
        question=record["question"],
        schema=record["json_schema"],
        include_vllm_suffix=include_vllm_suffix,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
