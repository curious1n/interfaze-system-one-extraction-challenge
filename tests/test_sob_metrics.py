"""Comprehensive unit tests for official SOB prompts and deterministic scorer."""

from __future__ import annotations

import json
import math

import pytest

from src.prompts import SYSTEM_PROMPT, VLLM_USER_SUFFIX, build_messages, format_user_prompt
from src.sob_metrics import (
    MODALITY_WEIGHTS,
    aggregate_cross_modality,
    aggregate_modality_metrics,
    compute_coverage_gate,
    evaluate_prediction,
    extract_json_official,
    flatten_leaf_paths,
    has_think_block,
    starts_with_brace,
    strip_think_block,
)

SAMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "person": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "nickname": {"type": "string"},
            },
            "required": ["name", "age"],
        },
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "score": {"type": "number"},
                },
                "required": ["title", "score"],
            },
        },
    },
    "required": ["person", "items"],
}

SAMPLE_GT = {
    "person": {"name": "Ada Lovelace", "age": 36},
    "items": [
        {"title": "Note G", "score": 10},
        {"title": "Engine", "score": 9.5},
    ],
}


def test_prompts_match_official_format():
    assert "Do not output anything except the JSON object." in SYSTEM_PROMPT
    assert "- If unknown, return null:" in SYSTEM_PROMPT
    rec = {
        "context": "Ada was born in 1815.",
        "question": "Who is mentioned?",
        "json_schema": json.dumps({"type": "object", "properties": {"name": {"type": "string"}}}),
    }
    msgs = build_messages(rec)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"].startswith("Context:\nAda was born in 1815.\n\nQuestion: Who is mentioned?")
    assert msgs[1]["content"].endswith(VLLM_USER_SUFFIX)

    no_suffix = format_user_prompt("ctx", "q", {"type": "object"}, include_vllm_suffix=False)
    assert not no_suffix.endswith(VLLM_USER_SUFFIX)


def test_flatten_leaf_paths_positional():
    leafs = flatten_leaf_paths(SAMPLE_GT)
    assert leafs == {
        "person.name": "Ada Lovelace",
        "person.age": 36,
        "items[0].title": "Note G",
        "items[0].score": 10,
        "items[1].title": "Engine",
        "items[1].score": 9.5,
    }


def test_perfect_prediction_and_contract_telemetry():
    raw = json.dumps(SAMPLE_GT, separators=(",", ":"))
    res = evaluate_prediction(
        raw_response=raw,
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="hard",
    )
    assert res["json_parse_success"] == 1.0
    assert res["schema_compliance"] == 1.0
    assert res["coverage_gate"] == 1.0
    assert res["leaf_value_em"] == 1.0
    assert res["value_token_f1"] == 1.0
    assert res["hier_path_recall"] == 1.0
    assert res["path_set_f1"] == 1.0
    assert res["type_precision"] == 1.0
    assert res["strict_json_em"] == 1.0
    assert res["starts_with_brace"] == 1.0
    assert res["has_think_block"] == 0.0
    assert res["failure_modes"] == []
    assert res["primary_failure_mode"] == "none"
    assert res["difficulty_weight"] == 3.0


def test_optional_key_null_breaks_non_nullable_schema():
    # Emitting null for an optional "type": "string" key violates Draft7 -> hardening = 0
    pred = {
        "person": {"name": "Ada Lovelace", "age": 36, "nickname": None},
        "items": SAMPLE_GT["items"],
    }
    res = evaluate_prediction(
        raw_response=json.dumps(pred),
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="medium",
    )
    assert res["json_parse_success"] == 1.0
    assert res["schema_compliance"] == 0.0
    assert res["hardening"] == 0.0
    assert res["leaf_value_em"] == 0.0
    assert res["value_token_f1"] == 0.0
    assert res["raw_leaf_value_em"] == 1.0
    assert "schema_error" in res["failure_modes"]
    assert "null_for_optional_key" in res["failure_modes"]
    assert "type_error" in res["failure_modes"]
    assert "extra_paths" in res["failure_modes"]


def test_optional_key_null_when_nullable_hurts_path_f1_and_coverage_gate():
    nullable_schema = json.loads(json.dumps(SAMPLE_SCHEMA))
    nullable_schema["properties"]["person"]["properties"]["nickname"]["type"] = ["string", "null"]
    # 6 GT leaves, 7 pred leaves -> overlap=6, prec=6/7, rec=1.0 -> F1 = 12/13 = 0.92307 < 0.95!
    pred = {
        "person": {"name": "Ada Lovelace", "age": 36, "nickname": None},
        "items": SAMPLE_GT["items"],
    }
    res = evaluate_prediction(
        raw_response=json.dumps(pred),
        ground_truth=SAMPLE_GT,
        schema=nullable_schema,
        modality="text",
        schema_complexity="hard",
    )
    assert res["schema_compliance"] == 1.0
    assert math.isclose(res["raw_path_set_f1"], 12 / 13, rel_tol=1e-6)
    assert res["coverage_gate"] == 0.0
    assert res["leaf_value_em"] == 0.0
    assert "coverage_gate_zeroed" in res["failure_modes"]
    assert "null_for_optional_key" in res["failure_modes"]


def test_coverage_gate_text_vs_image_audio():
    assert compute_coverage_gate("text", 0.9499) == 0.0
    assert compute_coverage_gate("text", 0.95) == 1.0
    assert compute_coverage_gate("text", 1.0) == 1.0

    # Image & audio: soft quadratic gate min(1.0, (f1 / 0.90)^2)
    assert math.isclose(compute_coverage_gate("image", 0.45), 0.25, rel_tol=1e-6)
    assert compute_coverage_gate("image", 0.90) == 1.0
    assert compute_coverage_gate("audio", 0.95) == 1.0
    assert compute_coverage_gate("audio", 0.0) == 0.0


def test_positional_array_order_matters():
    # Swapping array elements breaks exact positional leaf_value_em
    swapped = {
        "person": {"name": "Ada Lovelace", "age": 36},
        "items": [
            {"title": "Engine", "score": 9.5},
            {"title": "Note G", "score": 10},
        ],
    }
    res = evaluate_prediction(
        raw_response=json.dumps(swapped),
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="hard",
    )
    assert res["schema_compliance"] == 1.0
    assert res["coverage_gate"] == 1.0
    # 2 of 6 leaves match (person.name, person.age)
    assert math.isclose(res["leaf_value_em"], 2 / 6, rel_tol=1e-6)
    assert "value_mismatch_other" in res["failure_modes"]


def test_array_length_mismatch_and_near_match_case():
    pred = {
        "person": {"name": "ada lovelace", "age": 36},
        "items": [{"title": "Note G", "score": 10}],
    }
    res = evaluate_prediction(
        raw_response=json.dumps(pred),
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="image",
        schema_complexity="hard",
    )
    assert "array_length_mismatch" in res["failure_modes"]
    assert "missing_paths" in res["failure_modes"]
    assert "value_near_match_case_or_ws" in res["failure_modes"]
    # On image, soft coverage gate is nonzero (overlap=4, pred=4, gt=6 -> F1=0.8 -> (0.8/0.9)^2)
    assert math.isclose(res["raw_path_set_f1"], 0.8, rel_tol=1e-6)
    assert math.isclose(res["coverage_gate"], (0.8 / 0.9) ** 2, rel_tol=1e-6)


def test_think_block_official_vs_stripped_parsing():
    # Case A: think block has NO braces -> official regex finds JSON cleanly
    raw_no_brace = "Let me check the document.\n</think>\n\n" + json.dumps(SAMPLE_GT)
    assert has_think_block(raw_no_brace)
    assert not starts_with_brace(raw_no_brace)
    assert isinstance(extract_json_official(raw_no_brace), dict)
    res_a = evaluate_prediction(
        raw_response=raw_no_brace,
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="hard",
    )
    assert res_a["leaf_value_em"] == 1.0
    assert res_a["has_think_block"] == 1.0
    assert res_a["starts_with_brace"] == 0.0
    assert "think_overhead" in res_a["failure_modes"]

    # Case B: think block quotes braces {schema} -> official regex fails, strip_think recovers
    raw_with_brace = (
        "Schema wants {person, items}.\n</think>\n\n" + json.dumps(SAMPLE_GT)
    )
    assert strip_think_block(raw_with_brace).startswith("{")
    res_official = evaluate_prediction(
        raw_response=raw_with_brace,
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="hard",
        strip_think=False,
    )
    assert res_official["json_parse_success"] == 0.0
    assert res_official["leaf_value_em"] == 0.0
    assert "json_parse_error" in res_official["failure_modes"]

    res_stripped = evaluate_prediction(
        raw_response=raw_with_brace,
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="hard",
        strip_think=True,
    )
    assert res_stripped["json_parse_success"] == 1.0
    assert res_stripped["leaf_value_em"] == 1.0
    assert res_stripped["has_think_block"] == 1.0


def test_markdown_fence_parsing():
    raw = "```json\n" + json.dumps(SAMPLE_GT, indent=2) + "\n```"
    res = evaluate_prediction(
        raw_response=raw,
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="medium",
    )
    assert res["json_parse_success"] == 1.0
    assert res["leaf_value_em"] == 1.0
    assert res["has_markdown_fence"] == 1.0
    assert res["starts_with_brace"] == 0.0


def test_complexity_and_cross_modality_weighting():
    r_med = evaluate_prediction(
        raw_response=json.dumps(SAMPLE_GT),
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="medium",  # weight 2.0, score 1.0
    )
    r_hard = evaluate_prediction(
        raw_response="not valid json",
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="text",
        schema_complexity="hard",  # weight 3.0, score 0.0
    )
    text_summary = aggregate_modality_metrics([r_med, r_hard])
    # Unweighted mean = 0.5; weighted mean = (2*1 + 3*0) / 5 = 0.4
    assert math.isclose(text_summary["unweighted"]["leaf_value_em"], 0.5, rel_tol=1e-6)
    assert math.isclose(text_summary["weighted"]["leaf_value_em"], 0.4, rel_tol=1e-6)

    # Image perfect (1.0), audio zero (0.0)
    r_img = evaluate_prediction(
        raw_response=json.dumps(SAMPLE_GT),
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="image",
        schema_complexity="hard",
    )
    r_aud = evaluate_prediction(
        raw_response="{}",
        ground_truth=SAMPLE_GT,
        schema=SAMPLE_SCHEMA,
        modality="audio",
        schema_complexity="hard",
    )
    img_summary = aggregate_modality_metrics([r_img])
    aud_summary = aggregate_modality_metrics([r_aud])

    cross = aggregate_cross_modality({"text": text_summary, "image": img_summary, "audio": aud_summary})
    w_t, w_i, w_a = MODALITY_WEIGHTS["text"], MODALITY_WEIGHTS["image"], MODALITY_WEIGHTS["audio"]
    expected_em = (0.4 * w_t + 1.0 * w_i + 0.0 * w_a) / (w_t + w_i + w_a)
    expected_strict = (0.4 * w_t + 1.0 * w_i) / (w_t + w_i)  # text + image only
    assert math.isclose(cross["weighted"]["leaf_value_em"], expected_em, rel_tol=1e-5)
    assert math.isclose(cross["weighted"]["strict_json_em"], expected_strict, rel_tol=1e-5)
