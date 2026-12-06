"""Exact deterministic JigsawStack/sob evaluator and failure-mode analyzer.

Implements the official scoring formulas from `github.com/JigsawStack/sob`:
- `evaluate.py` (Draft7 schema validation, positional leaf flattening, exact leaf EM,
  SQuAD-style token F1, hardening gate, modality coverage gate, type precision,
  required key recall, strict JSON EM, difficulty weighting)
- `utils/utils.py` (`extract_json`)
- `scripts/build_leaderboard.py` (cross-modality weights: text=13054, image=602, audio=343)

Additionally computes System-1 contract telemetry (`starts_with_brace`, `has_think_block`,
`has_markdown_fence`) and granular per-row failure-mode diagnostics.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from jsonschema import Draft7Validator, ValidationError

DIFFICULTY_WEIGHTS: dict[str, float] = {
    "easy": 1.0,
    "medium": 2.0,
    "hard": 3.0,
}
WEIGHT_FIELD_PRIORITY = ("schema_complexity", "difficulty", "question_difficulty")

MODALITY_WEIGHTS: dict[str, int] = {
    "text": 13054,
    "image": 602,
    "audio": 343,
}
MODALITY_OFFICIAL_COUNTS: dict[str, int] = {
    "text": 5000,
    "image": 209,
    "audio": 115,
}
OFFICIAL_TOTAL_N = 5324

METRIC_KEYS = (
    "json_parse_success",
    "json_root_structured",
    "schema_valid_input",
    "schema_compliance",
    "leaf_value_em",
    "value_token_f1",
    "hier_path_recall",
    "path_set_f1",
    "type_precision",
    "required_key_recall",
    "strict_json_em",
    "raw_leaf_value_em",
    "raw_value_token_f1",
    "raw_path_set_f1",
    "coverage_gate",
    "starts_with_brace",
    "has_think_block",
    "has_markdown_fence",
)

LEADERBOARD_CORE_METRICS = (
    "leaf_value_em",
    "value_token_f1",
    "schema_compliance",
    "hier_path_recall",
    "path_set_f1",
    "type_precision",
)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
PUNCT_RE = re.compile(r"[^\w\s]")
INDEX_RE = re.compile(r"\[\d+\]")
THINK_PAIR_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_if_string(val: Any) -> Any:
    """Deserialize JSON string if needed; otherwise return as-is."""
    if isinstance(val, str):
        return json.loads(val)
    return val


def has_think_block(text: str | None) -> bool:
    """Return True if raw model output contains thinking tags (<think> or </think>)."""
    if not isinstance(text, str):
        return False
    lower = text.lower()
    return "<think>" in lower or "</think>" in lower


def starts_with_brace(text: str | None) -> bool:
    """Return True iff raw output token 1 starts directly with '{' (no leading whitespace/prefix)."""
    return isinstance(text, str) and text.startswith("{")


def has_markdown_fence(text: str | None) -> bool:
    """Return True if raw output contains markdown code fences."""
    return isinstance(text, str) and "```" in text


def strip_think_block(text: str) -> str:
    """Remove <think>...</think> or leading unclosed ...</think> prefix from completion text."""
    if not isinstance(text, str):
        return ""
    cleaned = THINK_PAIR_RE.sub("", text)
    # Qwen3.5 chat_template puts `<think>\n` in the generation prompt, so completions often
    # emit `...reasoning...\n</think>\n\n{...}` without an opening `<think>` tag.
    idx = cleaned.lower().rfind("</think>")
    if idx != -1:
        cleaned = cleaned[idx + len("</think>") :]
    return cleaned.strip()


def extract_json_official(text: Any) -> Any:
    """Exact replica of `JigsawStack/sob/utils/utils.py::extract_json`.

    1. Try `json.loads(text)` directly.
    2. Fallback to greedy `re.search(r"\\{.*\\}", text, re.DOTALL)` + `json.loads`.
    3. Return original `text` if parsing fails.
    """
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str):
        return text

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass

    return text


def parse_candidate(candidate_raw: Any, strip_think: bool = False) -> tuple[bool, Any]:
    """Parse candidate response into a Python JSON value matching official SOB semantics.

    When `candidate_raw` is already a dict/list, returns `(True, candidate_raw)`.
    When `candidate_raw` is a string, applies `extract_json_official` (optionally after
    stripping `<think>...</think>` if `strip_think=True`).
    """
    if isinstance(candidate_raw, (dict, list)):
        return True, candidate_raw
    if not isinstance(candidate_raw, str):
        return False, None
    source = strip_think_block(candidate_raw) if strip_think else candidate_raw
    extracted = extract_json_official(source)
    if isinstance(extracted, (dict, list)):
        return True, extracted
    return False, None


def is_valid_schema(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    try:
        Draft7Validator.check_schema(schema)
        return True
    except Exception:
        return False


def validates(candidate: Any, schema: dict[str, Any]) -> bool:
    try:
        Draft7Validator(schema).validate(candidate)
        return True
    except ValidationError:
        return False


def first_validation_error(candidate: Any, schema: dict[str, Any]) -> str | None:
    """Return concise Draft7 validation error message, or None if valid."""
    try:
        Draft7Validator(schema).validate(candidate)
        return None
    except ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        return f"{path}: {exc.message}"


def flatten_leaf_paths(value: Any, prefix: str = "") -> dict[str, Any]:
    """Exact replica of `evaluate.py::flatten_leaf_paths` (positional array indices)."""
    leafs: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else key
            leafs.update(flatten_leaf_paths(child, next_prefix))
        return leafs
    if isinstance(value, list):
        for idx, child in enumerate(value):
            next_prefix = f"{prefix}[{idx}]"
            leafs.update(flatten_leaf_paths(child, next_prefix))
        return leafs
    if prefix:
        leafs[prefix] = value
    return leafs


def flatten_present_paths(value: Any, prefix: str = "") -> set[str]:
    """Exact replica of `evaluate.py::flatten_present_paths`."""
    paths: set[str] = set()
    if prefix:
        paths.add(prefix)
    if isinstance(value, dict):
        for key, child in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else key
            paths.update(flatten_present_paths(child, next_prefix))
    elif isinstance(value, list):
        for idx, child in enumerate(value):
            next_prefix = f"{prefix}[{idx}]"
            paths.update(flatten_present_paths(child, next_prefix))
    return paths


def wildcard_path(path: str) -> str:
    return INDEX_RE.sub("[]", path)


def required_paths(schema: Any, prefix: str = "") -> list[str]:
    if not isinstance(schema, dict):
        return []
    schema_type = schema.get("type")
    results: list[str] = []
    if schema_type == "object":
        properties = schema.get("properties", {})
        for required_key in schema.get("required", []):
            child_schema = properties.get(required_key, {})
            child_prefix = f"{prefix}.{required_key}" if prefix else required_key
            results.append(child_prefix)
            results.extend(required_paths(child_schema, child_prefix))
    elif schema_type == "array":
        items_schema = schema.get("items", {})
        child_prefix = f"{prefix}[]" if prefix else "[]"
        results.extend(required_paths(items_schema, child_prefix))
    return results


def compute_required_key_recall(candidate: Any, schema: Any) -> tuple[float, list[str]]:
    req_paths = sorted(set(required_paths(schema)))
    if not req_paths:
        return 1.0, []
    present = {wildcard_path(path) for path in flatten_present_paths(candidate)}
    missing = [path for path in req_paths if path not in present]
    return ratio(len(req_paths) - len(missing), len(req_paths)), missing


def split_path(path: str) -> list[str | int]:
    parts: list[str | int] = []
    token = ""
    idx = 0
    while idx < len(path):
        char = path[idx]
        if char == ".":
            if token:
                parts.append(token)
                token = ""
            idx += 1
            continue
        if char == "[":
            if token:
                parts.append(token)
                token = ""
            end = path.index("]", idx)
            parts.append(int(path[idx + 1 : end]))
            idx = end + 1
            continue
        token += char
        idx += 1
    if token:
        parts.append(token)
    return parts


def normalize_schema_type(schema_type: Any) -> str | None:
    if isinstance(schema_type, list):
        non_null = [item for item in schema_type if item != "null"]
        if len(non_null) == 1:
            schema_type = non_null[0]
    if schema_type in {"string", "integer", "number", "boolean", "object", "array", "null"}:
        return str(schema_type)
    return None


def schema_type_for_path(schema: Any, path: str) -> str | None:
    if not isinstance(schema, dict):
        return None
    parts = split_path(path)
    current: Any = schema
    for part in parts:
        if isinstance(part, str):
            if current.get("type") != "object":
                return None
            current = current.get("properties", {}).get(part)
        else:
            if current.get("type") != "array":
                return None
            current = current.get("items")
        if current is None:
            return None
    return normalize_schema_type(current.get("type")) if isinstance(current, dict) else None


def json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) and not isinstance(value, bool):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "unknown"


def is_type_match(value: Any, expected_type: str) -> bool:
    actual = json_type_name(value)
    if actual == expected_type:
        return True
    if expected_type == "number" and actual == "integer":
        return True
    return False


def compute_type_precision(candidate: Any, schema: Any) -> float:
    pred_leafs = flatten_leaf_paths(candidate)
    if not pred_leafs:
        return 0.0
    matches = 0
    for path, value in pred_leafs.items():
        expected_type = schema_type_for_path(schema, path)
        if expected_type is not None and is_type_match(value, expected_type):
            matches += 1
    return ratio(matches, len(pred_leafs))


def exact_match_ratio(gt_leafs: dict[str, Any], pred_leafs: dict[str, Any]) -> float:
    if not gt_leafs:
        return 1.0
    matches = sum(
        1 for path, gt_val in gt_leafs.items() if path in pred_leafs and gt_val == pred_leafs[path]
    )
    return matches / len(gt_leafs)


def normalize_tokens(value: Any) -> list[str]:
    if value is None:
        text = "null"
    elif isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value)
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = ARTICLES_RE.sub(" ", text)
    text = " ".join(text.split())
    return text.split() if text else []


def token_f1(gt_value: Any, pred_value: Any) -> float:
    gt_tokens = normalize_tokens(gt_value)
    pred_tokens = normalize_tokens(pred_value)
    if not gt_tokens and not pred_tokens:
        return 1.0
    if not gt_tokens or not pred_tokens:
        return 0.0
    gt_counter = Counter(gt_tokens)
    pred_counter = Counter(pred_tokens)
    overlap = sum((gt_counter & pred_counter).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred_counter.values())
    recall = overlap / sum(gt_counter.values())
    return (2 * precision * recall) / (precision + recall)


def mean_token_f1(gt_leafs: dict[str, Any], pred_leafs: dict[str, Any]) -> float:
    if not gt_leafs:
        return 1.0
    return sum(token_f1(gt_val, pred_leafs.get(path)) for path, gt_val in gt_leafs.items()) / len(
        gt_leafs
    )


def compute_coverage_gate(modality: str, raw_path_set_f1: float) -> float:
    if modality == "text":
        return 1.0 if raw_path_set_f1 >= 0.95 else 0.0
    return min(1.0, (raw_path_set_f1 / 0.90) ** 2) if raw_path_set_f1 > 0.0 else 0.0


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def ratio(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def f1_from_counts(overlap: int, pred_total: int, gt_total: int) -> float:
    if pred_total == 0 or gt_total == 0:
        return 0.0
    precision = overlap / pred_total
    recall = overlap / gt_total
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def _collect_array_lengths(obj: Any, prefix: str = "") -> dict[str, int]:
    lengths: dict[str, int] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            nxt = f"{prefix}.{k}" if prefix else k
            lengths.update(_collect_array_lengths(v, nxt))
    elif isinstance(obj, list):
        lengths[prefix or "$root"] = len(obj)
        for i, item in enumerate(obj):
            lengths.update(_collect_array_lengths(item, f"{prefix}[{i}]"))
    return lengths


def _is_near_match_case_or_ws(gt_val: Any, pred_val: Any) -> bool:
    """Return True if gt_val != pred_val yet they match ignoring case and whitespace."""
    if gt_val == pred_val:
        return False
    if isinstance(gt_val, str) and isinstance(pred_val, str):
        norm_gt = " ".join(gt_val.strip().lower().split())
        norm_pred = " ".join(pred_val.strip().lower().split())
        return norm_gt == norm_pred
    return False


def _is_optional_schema_path(schema: Any, path: str) -> bool:
    """Check whether the final key in `path` is optional in its parent object schema."""
    if not isinstance(schema, dict):
        return False
    parts = split_path(path)
    if not parts or not isinstance(parts[-1], str):
        return False
    current: Any = schema
    for part in parts[:-1]:
        if isinstance(part, str):
            if current.get("type") != "object":
                return False
            current = current.get("properties", {}).get(part)
        else:
            if current.get("type") != "array":
                return False
            current = current.get("items")
        if not isinstance(current, dict):
            return False
    if current.get("type") != "object":
        return False
    key = parts[-1]
    props = current.get("properties", {})
    req = set(current.get("required", []))
    return key in props and key not in req


def classify_failure_modes(
    *,
    raw_text: str | None,
    candidate: Any,
    parsed_ok: bool,
    root_structured: bool,
    schema: Any,
    schema_valid_input: bool,
    schema_compliance: float,
    ground_truth: Any,
    gt_leafs: dict[str, Any],
    pred_leafs: dict[str, Any],
    coverage_gate: float,
    validation_error: str | None,
) -> tuple[list[str], str]:
    """Classify all failure modes present on a prediction and pick a primary cause."""
    modes: list[str] = []

    if has_think_block(raw_text):
        modes.append("think_overhead")

    if not parsed_ok or not root_structured:
        modes.append("json_parse_error")
        return modes, "json_parse_error"

    if schema_compliance == 0.0:
        modes.append("schema_error")

    # Check null emitted for optional key omitted in ground truth
    null_opt = False
    for path, val in pred_leafs.items():
        if val is None and path not in gt_leafs:
            if _is_optional_schema_path(schema, path):
                null_opt = True
                break
    if null_opt:
        modes.append("null_for_optional_key")

    # Check type errors (leaf type mismatch or Draft7 type error)
    has_type_err = False
    if schema_valid_input:
        for path, val in pred_leafs.items():
            expected_type = schema_type_for_path(schema, path)
            if expected_type is not None and not is_type_match(val, expected_type):
                has_type_err = True
                break
    if not has_type_err and validation_error and "is not of type" in validation_error:
        has_type_err = True
    if has_type_err:
        modes.append("type_error")

    gt_keys = set(gt_leafs.keys())
    pred_keys = set(pred_leafs.keys())
    if gt_keys - pred_keys:
        modes.append("missing_paths")
    if pred_keys - gt_keys:
        modes.append("extra_paths")

    gt_arr_lens = _collect_array_lengths(ground_truth)
    pred_arr_lens = _collect_array_lengths(candidate)
    if any(
        path in pred_arr_lens and pred_arr_lens[path] != gt_len
        for path, gt_len in gt_arr_lens.items()
    ):
        modes.append("array_length_mismatch")

    near_match = False
    other_mismatch = False
    for path in gt_keys & pred_keys:
        gt_val = gt_leafs[path]
        pred_val = pred_leafs[path]
        if gt_val != pred_val:
            if _is_near_match_case_or_ws(gt_val, pred_val):
                near_match = True
            else:
                other_mismatch = True

    if near_match:
        modes.append("value_near_match_case_or_ws")
    if other_mismatch:
        modes.append("value_mismatch_other")

    if schema_compliance == 1.0 and coverage_gate == 0.0:
        modes.append("coverage_gate_zeroed")

    # Determine primary failure mode (excluding think_overhead when accuracy is perfect)
    priority = (
        "json_parse_error",
        "null_for_optional_key",
        "type_error",
        "schema_error",
        "coverage_gate_zeroed",
        "array_length_mismatch",
        "missing_paths",
        "extra_paths",
        "value_near_match_case_or_ws",
        "value_mismatch_other",
    )
    primary = "none"
    for tag in priority:
        if tag in modes:
            primary = tag
            break
    return modes, primary


def resolve_difficulty(metadata: dict[str, Any]) -> tuple[str, str, float]:
    """Resolve weighting difficulty matching `evaluate.py` priority."""
    for field_name in WEIGHT_FIELD_PRIORITY:
        cand = metadata.get(field_name)
        if cand in DIFFICULTY_WEIGHTS:
            return str(cand), field_name, DIFFICULTY_WEIGHTS[str(cand)]
    return "unknown", "unknown", 0.0


def evaluate_prediction(
    *,
    raw_response: Any,
    ground_truth: Any,
    schema: Any,
    modality: str = "text",
    record_id: str = "",
    schema_complexity: str | None = None,
    question_difficulty: str | None = None,
    strip_think: bool = False,
) -> dict[str, Any]:
    """Evaluate a single model prediction with exact official SOB formulas + diagnostics."""
    schema_obj = parse_if_string(schema) if isinstance(schema, str) else schema
    gt_obj = parse_if_string(ground_truth) if isinstance(ground_truth, str) else ground_truth

    meta = {
        "schema_complexity": schema_complexity,
        "difficulty": question_difficulty,
        "question_difficulty": question_difficulty,
    }
    difficulty, weighting_basis, difficulty_weight = resolve_difficulty(meta)
    known_difficulty = 1.0 if difficulty in DIFFICULTY_WEIGHTS else 0.0

    raw_text = raw_response if isinstance(raw_response, str) else None
    schema_valid = is_valid_schema(schema_obj)
    schema_valid_input = 1.0 if schema_valid else 0.0

    parsed_ok, candidate = parse_candidate(raw_response, strip_think=strip_think)
    root_structured_bool = parsed_ok and isinstance(candidate, (dict, list))
    root_structured = 1.0 if root_structured_bool else 0.0

    validation_error = None
    if parsed_ok and root_structured_bool and schema_valid:
        validation_error = first_validation_error(candidate, schema_obj)
        schema_compliance = 1.0 if validation_error is None else 0.0
    else:
        schema_compliance = 0.0

    gt_leafs = flatten_leaf_paths(gt_obj)
    pred_leafs = flatten_leaf_paths(candidate) if root_structured_bool else {}

    overlap = len(set(gt_leafs) & set(pred_leafs))
    raw_path_recall = ratio(overlap, len(gt_leafs))
    raw_path_set_f1 = f1_from_counts(overlap, len(pred_leafs), len(gt_leafs))
    raw_leaf_em = exact_match_ratio(gt_leafs, pred_leafs)
    raw_value_token_f1 = mean_token_f1(gt_leafs, pred_leafs)
    raw_type_precision = (
        compute_type_precision(candidate, schema_obj)
        if root_structured_bool and schema_valid
        else 0.0
    )
    required_key_recall, missing_required_paths = (
        compute_required_key_recall(candidate, schema_obj)
        if root_structured_bool and schema_valid
        else (0.0, required_paths(schema_obj))
    )

    hardening = 1.0 if parsed_ok and root_structured_bool and schema_compliance == 1.0 else 0.0
    coverage_gate = compute_coverage_gate(modality, raw_path_set_f1)

    leaf_value_em = raw_leaf_em * hardening * coverage_gate
    value_token_f1 = raw_value_token_f1 * hardening * coverage_gate
    hier_path_recall = raw_path_recall * hardening
    path_set_f1 = raw_path_set_f1 * hardening
    type_precision = raw_type_precision * hardening
    strict_json_em = (
        1.0
        if root_structured_bool and canonical_json(candidate) == canonical_json(gt_obj)
        else 0.0
    )

    failure_modes, primary_failure_mode = classify_failure_modes(
        raw_text=raw_text,
        candidate=candidate,
        parsed_ok=parsed_ok,
        root_structured=root_structured_bool,
        schema=schema_obj,
        schema_valid_input=schema_valid,
        schema_compliance=schema_compliance,
        ground_truth=gt_obj,
        gt_leafs=gt_leafs,
        pred_leafs=pred_leafs,
        coverage_gate=coverage_gate,
        validation_error=validation_error,
    )

    return {
        "record_id": record_id,
        "modality": modality,
        "schema_complexity": schema_complexity or "unknown",
        "question_difficulty": question_difficulty or "unknown",
        "difficulty": difficulty,
        "weighting_basis": weighting_basis,
        "difficulty_weight": difficulty_weight,
        "known_difficulty": known_difficulty,
        "json_parse_success": 1.0 if parsed_ok else 0.0,
        "json_root_structured": root_structured,
        "schema_valid_input": schema_valid_input,
        "schema_compliance": schema_compliance,
        "hardening": hardening,
        "coverage_gate": coverage_gate,
        "leaf_value_em": leaf_value_em,
        "value_token_f1": value_token_f1,
        "hier_path_recall": hier_path_recall,
        "path_set_f1": path_set_f1,
        "type_precision": type_precision,
        "required_key_recall": required_key_recall,
        "strict_json_em": strict_json_em,
        "raw_leaf_value_em": raw_leaf_em,
        "raw_value_token_f1": raw_value_token_f1,
        "raw_path_set_f1": raw_path_set_f1,
        "raw_path_recall": raw_path_recall,
        "raw_type_precision": raw_type_precision,
        "starts_with_brace": 1.0 if starts_with_brace(raw_text) else 0.0,
        "has_think_block": 1.0 if has_think_block(raw_text) else 0.0,
        "has_markdown_fence": 1.0 if has_markdown_fence(raw_text) else 0.0,
        "validation_error": validation_error,
        "missing_gt_paths": sorted(set(gt_leafs) - set(pred_leafs)),
        "extra_pred_paths": sorted(set(pred_leafs) - set(gt_leafs)),
        "missing_required_paths": missing_required_paths,
        "failure_modes": failure_modes,
        "primary_failure_mode": primary_failure_mode,
        "num_gt_leaves": len(gt_leafs),
        "num_pred_leaves": len(pred_leafs),
    }


def arithmetic_mean(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return sum(float(r[key]) for r in rows) / len(rows)


def weighted_mean(rows: list[dict[str, Any]], key: str) -> float:
    total_w = sum(float(r.get("difficulty_weight", 0.0)) for r in rows)
    if total_w <= 0.0:
        return arithmetic_mean(rows, key)
    return sum(float(r[key]) * float(r.get("difficulty_weight", 0.0)) for r in rows) / total_w


def aggregate_modality_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute unweighted & schema-complexity-weighted means + failure taxonomy for a split."""
    n = len(rows)
    unweighted = {k: round(arithmetic_mean(rows, k), 6) for k in METRIC_KEYS}
    weighted = {k: round(weighted_mean(rows, k), 6) for k in METRIC_KEYS}

    mode_counts: Counter[str] = Counter()
    primary_counts: Counter[str] = Counter()
    for row in rows:
        for tag in row.get("failure_modes", []):
            mode_counts[tag] += 1
        primary_counts[row.get("primary_failure_mode", "none")] += 1

    return {
        "num_records": n,
        "total_difficulty_weight": round(sum(float(r.get("difficulty_weight", 0.0)) for r in rows), 2),
        "weighted": weighted,
        "unweighted": unweighted,
        "failure_mode_counts": dict(mode_counts.most_common()),
        "failure_mode_rates": {k: round(v / max(1, n), 6) for k, v in mode_counts.most_common()},
        "primary_failure_counts": dict(primary_counts.most_common()),
        "primary_failure_rates": {
            k: round(v / max(1, n), 6) for k, v in primary_counts.most_common()
        },
    }


def aggregate_cross_modality(
    modality_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate across text/image/audio using official JigsawStack/sob weights (13054, 602, 343)."""
    weighted_agg: dict[str, float] = {}
    unweighted_macro: dict[str, float] = {}

    present = [m for m in ("text", "image", "audio") if m in modality_summaries]
    for key in METRIC_KEYS:
        if key == "strict_json_em":
            # Official leaderboard aggregates strict_json_em over text + image only
            mods = [m for m in ("text", "image") if m in modality_summaries]
        else:
            mods = present

        if not mods:
            weighted_agg[key] = 0.0
            unweighted_macro[key] = 0.0
            continue

        total_w = sum(MODALITY_WEIGHTS[m] for m in mods)
        weighted_agg[key] = round(
            sum(modality_summaries[m]["weighted"][key] * MODALITY_WEIGHTS[m] for m in mods)
            / total_w,
            6,
        )
        unweighted_macro[key] = round(
            sum(modality_summaries[m]["unweighted"][key] for m in mods) / len(mods),
            6,
        )

    # Official leaderboard 7-metric raw overall (6 core metrics + strict_json_em)
    seven_metrics = list(LEADERBOARD_CORE_METRICS) + ["strict_json_em"]
    overall_raw = sum(weighted_agg[k] for k in seven_metrics) / len(seven_metrics)
    n_eval = sum(modality_summaries[m]["num_records"] for m in present)
    coverage = min(1.0, n_eval / OFFICIAL_TOTAL_N)
    overall_adj = overall_raw * coverage

    return {
        "modalities_included": present,
        "n_eval": n_eval,
        "coverage": round(coverage, 6),
        "weights_used": {m: MODALITY_WEIGHTS[m] for m in present},
        "weighted": weighted_agg,
        "unweighted_macro": unweighted_macro,
        "leaderboard_overall_raw": round(overall_raw, 6),
        "leaderboard_overall_adj": round(overall_adj, 6),
    }
