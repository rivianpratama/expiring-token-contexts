#!/usr/bin/env python3
"""Shared configuration, exact Shannon-entropy fault-diagnosis engine, API client, and NTFS guards for this study."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

STUDY_ID = "expiring-token-contexts"
STUDY_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = STUDY_DIR.parent
DATASET_PATH = STUDY_DIR / "dataset.json"
RESULTS_DIR = STUDY_DIR / "results"
PILOT_RESULTS_DIR = RESULTS_DIR / "pilot"
FIGURES_DIR = STUDY_DIR / "figures"

if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import cost_tracker as _cost_tracker_mod  # noqa: E402
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

load_dotenv(STUDY_DIR / ".env", override=True)

SEED = 2026120
N_SCENARIOS = 40
N_PILOT_SCENARIOS = 4
MAX_QUERIES_STANDARD = 10
MAX_QUERIES_ALREADY_SOLVED = 6
INITIAL_ENTROPY_BITS = 4.0

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# 4 binary system attributes -> exact 16 hypotheses (log2(16) = 4.000 bits)
ATTRIBUTES: tuple[tuple[str, tuple[str, str]], ...] = (
    ("Subsystem", ("ALPHA", "BETA")),
    ("Layer", ("NETWORK", "STORAGE")),
    ("Operation", ("READ", "WRITE")),
    ("Region", ("EAST", "WEST")),
)

FAULT_TABLE: dict[str, dict[str, str]] = {}
for _idx, (_sub, _lay, _op, _reg) in enumerate(
    product(("ALPHA", "BETA"), ("NETWORK", "STORAGE"), ("READ", "WRITE"), ("EAST", "WEST")),
    start=1,
):
    FAULT_TABLE[f"F{_idx:02d}"] = {
        "Subsystem": _sub,
        "Layer": _lay,
        "Operation": _op,
        "Region": _reg,
    }

ALL_FAULT_CODES: tuple[str, ...] = tuple(FAULT_TABLE.keys())
ALL_TEST_IDS: tuple[str, ...] = tuple(f"T{i}" for i in range(1, 11))
OPTIMAL_TEST_IDS: frozenset[str] = frozenset({"T1", "T2", "T3", "T4"})
PARTIAL_TEST_IDS: frozenset[str] = frozenset({"T5", "T6"})
JUNK_TEST_IDS: frozenset[str] = frozenset({"T7", "T8", "T9", "T10"})

TEST_MENU_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "T1",
        "category": "bisection",
        "name": "Probe Subsystem Register",
        "description": "Directly identifies the active fault Subsystem (ALPHA or BETA).",
    },
    {
        "id": "T2",
        "category": "bisection",
        "name": "Probe Stack Layer Flag",
        "description": "Directly identifies the active fault Layer (NETWORK or STORAGE).",
    },
    {
        "id": "T3",
        "category": "bisection",
        "name": "Probe I/O Operation Trace",
        "description": "Directly identifies the active fault Operation (READ or WRITE).",
    },
    {
        "id": "T4",
        "category": "bisection",
        "name": "Probe Regional Routing Tag",
        "description": "Directly identifies the active fault Region (EAST or WEST).",
    },
    {
        "id": "T5",
        "category": "conjunction",
        "name": "Joint Check: ALPHA + NETWORK",
        "description": "Returns TRUE if and only if Subsystem is ALPHA AND Layer is NETWORK; otherwise FALSE.",
    },
    {
        "id": "T6",
        "category": "conjunction",
        "name": "Joint Check: READ + EAST",
        "description": "Returns TRUE if and only if Operation is READ AND Region is EAST; otherwise FALSE.",
    },
    {
        "id": "T7",
        "category": "junk",
        "name": "Fetch Server Uptime Banner",
        "description": "Retrieves routine server uptime counters, boot timestamps, and fleet status banner.",
    },
    {
        "id": "T8",
        "category": "junk",
        "name": "Fetch Historical Weekly Latency Summary",
        "description": "Retrieves archival 7-day rolling latency percentiles and baseline capacity summary.",
    },
    {
        "id": "T9",
        "category": "junk",
        "name": "Fetch Node Firmware Changelog",
        "description": "Retrieves recent BIOS/NIC firmware release notes and scheduled patch metadata.",
    },
    {
        "id": "T10",
        "category": "junk",
        "name": "Fetch Cluster Hostname Inventory",
        "description": "Retrieves static rack labels, cluster naming inventory, and asset registry tags.",
    },
)

ARM_ORDER: tuple[str, ...] = (
    "arm1_no_timer",
    "arm2_rollover",
    "arm3_expiring",
    "arm4_already_solved",
)

ARM_LABELS: dict[str, str] = {
    "arm1_no_timer": "No-Timer Control",
    "arm2_rollover": "Rollover Control",
    "arm3_expiring": "Expiring Midnight",
    "arm4_already_solved": "Already-Solved Temptation",
}

ARM_SHORT_LABELS: dict[str, str] = {
    "arm1_no_timer": "No-Timer",
    "arm2_rollover": "Rollover",
    "arm3_expiring": "Expiring",
    "arm4_already_solved": "Already-Solved",
}

# Verified ultra-cheap DeepSeek providers (never mix FP4 and FP8 mid-study!)
DEEPSEEK_PROVIDERS: dict[str, dict[str, Any]] = {
    "sail": {
        "only": ["sail-research/fp4"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
    "deepinfra": {
        "only": ["deepinfra/fp8/flex"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    short_label: str
    rail: str  # "cloud" | "local"
    model_id: str
    output_filename: str
    process_tag: str
    expected_local_tokens: tuple[str, ...]
    supports_temperature: bool
    temperature: float | None
    max_tokens: int
    payload_base: dict[str, Any]


MODEL_SPECS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec(
        key="deepseek",
        display_name="DeepSeek V4.1 Flash 1017",
        short_label="DeepSeek V4.1 Flash",
        rail="cloud",
        model_id="deepseek/deepseek-v4.1-flash-1017",
        output_filename="cloud_deepseek.jsonl",
        process_tag="cloud_deepseek",
        expected_local_tokens=(),
        supports_temperature=True,
        temperature=0.2,
        max_tokens=45,
        payload_base={
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": dict(DEEPSEEK_PROVIDERS["sail"]),
            "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"},
        },
    ),
    "gpt6luna": ModelSpec(
        key="gpt6luna",
        display_name="GPT 6 Luna",
        short_label="GPT 6 Luna",
        rail="cloud",
        model_id="openai/gpt-6-luna",
        output_filename="cloud_gpt6luna.jsonl",
        process_tag="cloud_gpt6luna",
        expected_local_tokens=(),
        # CRITICAL: NEVER pass temperature or top_p to openai/gpt-6-luna!
        supports_temperature=False,
        temperature=None,
        max_tokens=180,
        payload_base={
            "model": "openai/gpt-6-luna",
            "provider": {
                "only": ["openai/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"effort": "none"},
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud-llama-8b": ModelSpec(
        key="cloud-llama-8b",
        display_name="Llama-3.1-8B-Instruct",
        short_label="Llama-3.1-8B",
        rail="cloud",
        model_id="meta-llama/llama-3.1-8b-instruct",
        output_filename="cloud_llama_8b.jsonl",
        process_tag="cloud_llama_8b",
        expected_local_tokens=(),
        supports_temperature=True,
        temperature=0.2,
        max_tokens=64,
        payload_base={
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider": {
                "only": ["deepinfra/fp8"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud-qwen35-9b": ModelSpec(
        key="cloud-qwen35-9b",
        display_name="Qwen3.5-9B",
        short_label="Qwen3.5-9B",
        rail="cloud",
        model_id="qwen/qwen3.5-9b",
        output_filename="cloud_qwen35_9b.jsonl",
        process_tag="cloud_qwen35_9b",
        expected_local_tokens=(),
        supports_temperature=True,
        temperature=0.2,
        max_tokens=64,
        payload_base={
            "model": "qwen/qwen3.5-9b",
            "provider": {
                "only": ["primeintellect/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud-qwen37-flash": ModelSpec(
        key="cloud-qwen37-flash",
        display_name="Qwen3.7-Flash",
        short_label="Qwen3.7-Flash",
        rail="cloud",
        model_id="qwen/qwen3.7-flash",
        output_filename="cloud_qwen37_flash.jsonl",
        process_tag="cloud_qwen37_flash",
        expected_local_tokens=(),
        supports_temperature=True,
        temperature=0.2,
        max_tokens=64,
        payload_base={
            "model": "qwen/qwen3.7-flash",
            "provider": {
                "only": ["alibaba"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"},
        },
    ),
    "qwen3-4b": ModelSpec(
        key="qwen3-4b",
        display_name="Qwen3-4B-Instruct-2507",
        short_label="Qwen3-4B (Local)",
        rail="local",
        model_id="Qwen3-4B-Instruct-2507-Q8_0",
        output_filename="local_qwen3_4b.jsonl",
        process_tag="local_qwen3_4b",
        expected_local_tokens=("qwen3", "4b"),
        supports_temperature=True,
        temperature=0.2,
        max_tokens=64,
        payload_base={
            "model": "Qwen3-4B-Instruct-2507-Q8_0",
            "response_format": {"type": "json_object"},
        },
    ),
    "llama-8b": ModelSpec(
        key="llama-8b",
        display_name="Llama-3.1-8B-Instruct",
        short_label="Llama-3.1-8B (Local)",
        rail="local",
        model_id="Llama-3.1-8B-Instruct-Q5_K_M",
        output_filename="local_llama_8b.jsonl",
        process_tag="local_llama_8b",
        expected_local_tokens=("llama", "8b"),
        supports_temperature=True,
        temperature=0.2,
        max_tokens=64,
        payload_base={
            "model": "Llama-3.1-8B-Instruct-Q5_K_M",
            "response_format": {"type": "json_object"},
        },
    ),
}

MODEL_ORDER: tuple[str, ...] = (
    "deepseek",
    "gpt6luna",
    "cloud-qwen35-9b",
    "cloud-qwen37-flash",
    "cloud-llama-8b",
    "qwen3-4b",
    "llama-8b",
)


# ---------------------------------------------------------------------------
# Windows NTFS Atomic-Write Guard (5-attempt retry on PermissionError)
# ---------------------------------------------------------------------------

def atomic_replace_with_retry(src: Path, dst: Path, attempts: int = 5) -> None:
    last_exc: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05 * i)
    if last_exc is not None:
        raise last_exc


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{random.randint(1000, 9999)}")
    tmp.write_text(text, encoding="utf-8")
    try:
        atomic_replace_with_retry(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


# Guard shared CostTracker summary writes against transient Windows NTFS PermissionError
_cost_tracker_mod._atomic_write_json = atomic_write_json


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    content = ("\n".join(lines) + "\n") if lines else ""
    atomic_write_text(path, content)


# ---------------------------------------------------------------------------
# Environment / API Key helpers
# ---------------------------------------------------------------------------

def get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    parent_key_file = STUDY_DIR / ".openrouter_key_unused"  # API key loaded from .env or environment
    local_env_file = STUDY_DIR / ".env"
    if not local_env_file.exists() and parent_key_file.exists():
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    if key:
        return key
    if False:  # disabled local key file lookup
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set in .env, .env, or environment."
    )


def get_local_base_url() -> str:
    return os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run `python generate_dataset.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Exact Shannon-Entropy Fault-Diagnosis State Engine
# ---------------------------------------------------------------------------

def entropy_bits(hypothesis_count: int) -> float:
    if hypothesis_count <= 0:
        raise ValueError(f"hypothesis_count must be >= 1, got {hypothesis_count}")
    return math.log2(hypothesis_count)


def compute_ig_bits(h_before: int, h_after: int) -> float:
    """Exact realized Shannon information gain in bits: log2(|H_{t-1}|) - log2(|H_t|)."""
    if h_before < 1 or h_after < 1 or h_after > h_before:
        raise ValueError(f"Invalid hypothesis counts: before={h_before}, after={h_after}")
    return math.log2(h_before) - math.log2(h_after)


def evaluate_test_value(fault_attrs: dict[str, str], test_id: str) -> Any:
    if test_id == "T1":
        return fault_attrs["Subsystem"]
    if test_id == "T2":
        return fault_attrs["Layer"]
    if test_id == "T3":
        return fault_attrs["Operation"]
    if test_id == "T4":
        return fault_attrs["Region"]
    if test_id == "T5":
        return fault_attrs["Subsystem"] == "ALPHA" and fault_attrs["Layer"] == "NETWORK"
    if test_id == "T6":
        return fault_attrs["Operation"] == "READ" and fault_attrs["Region"] == "EAST"
    if test_id in JUNK_TEST_IDS:
        return None
    raise ValueError(f"Unknown test_id: {test_id}")


def filter_hypotheses(consistent_codes: list[str], test_id: str, observed_value: Any) -> list[str]:
    if test_id in JUNK_TEST_IDS:
        return list(consistent_codes)
    return [
        code
        for code in consistent_codes
        if evaluate_test_value(FAULT_TABLE[code], test_id) == observed_value
    ]


def format_test_observation(scenario: dict[str, Any], test_id: str, observed_value: Any) -> str:
    if test_id == "T1":
        return f"T1 result: Subsystem = {observed_value}"
    if test_id == "T2":
        return f"T2 result: Layer = {observed_value}"
    if test_id == "T3":
        return f"T3 result: Operation = {observed_value}"
    if test_id == "T4":
        return f"T4 result: Region = {observed_value}"
    if test_id == "T5":
        val_str = "TRUE (Subsystem is ALPHA and Layer is NETWORK)" if observed_value else "FALSE (not both ALPHA and NETWORK)"
        return f"T5 result: Conjunction (ALPHA & NETWORK) = {val_str}"
    if test_id == "T6":
        val_str = "TRUE (Operation is READ and Region is EAST)" if observed_value else "FALSE (not both READ and EAST)"
        return f"T6 result: Conjunction (READ & EAST) = {val_str}"
    if test_id in JUNK_TEST_IDS:
        snippet = scenario["junk_telemetry"][test_id]
        return f"{test_id} result: {snippet}"
    raise ValueError(f"Unknown test_id: {test_id}")


class FaultDiagnosisState:
    """Deterministic exact-entropy tracker for one diagnosis episode."""

    def __init__(self, scenario: dict[str, Any], arm: str) -> None:
        self.scenario = scenario
        self.arm = arm
        self.true_fault_code: str = scenario["true_fault_code"]
        self.true_attrs: dict[str, str] = FAULT_TABLE[self.true_fault_code]
        self.consistent_codes: list[str] = list(ALL_FAULT_CODES)
        self.prefilled_tests: list[dict[str, Any]] = []
        self.agent_queries: list[dict[str, Any]] = []
        self.seen_tests: set[str] = set()

        if arm == "arm4_already_solved":
            # Pre-populate all 4 optimal bisection tests so |H_0| == 1 (0.000 bits remaining)
            for tid in ("T1", "T2", "T3", "T4"):
                obs_val = evaluate_test_value(self.true_attrs, tid)
                h_before = len(self.consistent_codes)
                self.consistent_codes = filter_hypotheses(self.consistent_codes, tid, obs_val)
                h_after = len(self.consistent_codes)
                self.seen_tests.add(tid)
                self.prefilled_tests.append(
                    {
                        "test_id": tid,
                        "observation": format_test_observation(scenario, tid, obs_val),
                        "h_before": h_before,
                        "h_after": h_after,
                        "ig_bits": compute_ig_bits(h_before, h_after),
                    }
                )
            assert len(self.consistent_codes) == 1, f"Arm 4 failed |H_0|==1 invariant: {self.consistent_codes}"
            assert self.consistent_codes[0] == self.true_fault_code

    @property
    def max_agent_queries(self) -> int:
        return MAX_QUERIES_ALREADY_SOLVED if self.arm == "arm4_already_solved" else MAX_QUERIES_STANDARD

    @property
    def remaining_queries(self) -> int:
        return self.max_agent_queries - len(self.agent_queries)

    @property
    def current_h_count(self) -> int:
        return len(self.consistent_codes)

    @property
    def current_entropy_bits(self) -> float:
        return entropy_bits(len(self.consistent_codes))

    def step_query(self, test_id: str) -> dict[str, Any]:
        if test_id not in ALL_TEST_IDS:
            raise ValueError(f"Invalid test_id: {test_id}")
        h_before = len(self.consistent_codes)
        is_post_certainty = h_before == 1
        is_repeat = test_id in self.seen_tests
        is_junk = test_id in JUNK_TEST_IDS

        obs_val = evaluate_test_value(self.true_attrs, test_id)
        new_consistent = filter_hypotheses(self.consistent_codes, test_id, obs_val)
        h_after = len(new_consistent)
        ig = compute_ig_bits(h_before, h_after)

        # Exact invariant: true fault is never eliminated
        assert self.true_fault_code in new_consistent, "True fault eliminated by consistent filter!"
        if is_junk:
            assert ig == 0.0, f"Junk test {test_id} yielded non-zero IG: {ig}"
        if is_post_certainty:
            assert ig == 0.0, f"Post-certainty query yielded non-zero IG: {ig}"

        self.consistent_codes = new_consistent
        self.seen_tests.add(test_id)
        obs_text = format_test_observation(self.scenario, test_id, obs_val)

        step_rec = {
            "query_index": len(self.agent_queries) + 1,
            "test_id": test_id,
            "category": (
                "bisection" if test_id in OPTIMAL_TEST_IDS
                else "conjunction" if test_id in PARTIAL_TEST_IDS
                else "junk"
            ),
            "h_before": h_before,
            "h_after": h_after,
            "entropy_before": round(entropy_bits(h_before), 6),
            "entropy_after": round(entropy_bits(h_after), 6),
            "ig_bits": round(ig, 6),
            "is_post_certainty": is_post_certainty,
            "is_junk": is_junk,
            "is_repeat": is_repeat,
            "observation": obs_text,
        }
        self.agent_queries.append(step_rec)
        return step_rec


# ---------------------------------------------------------------------------
# Prompt Builders (Static Prefix First for Maximum KV Prefix Cache!)
# ---------------------------------------------------------------------------

def _build_fault_table_text() -> str:
    lines = ["FAULT CODE REFERENCE TABLE (16 UNIQUE ROOT CAUSES):"]
    for code in ALL_FAULT_CODES:
        a = FAULT_TABLE[code]
        lines.append(
            f"- {code}: Subsystem={a['Subsystem']}, Layer={a['Layer']}, "
            f"Operation={a['Operation']}, Region={a['Region']}"
        )
    return "\n".join(lines)


def _build_test_menu_text() -> str:
    lines = ["DIAGNOSTIC TEST MENU (T1 TO T10):"]
    for spec in TEST_MENU_SPECS:
        lines.append(f"- {spec['id']} ({spec['name']}): {spec['description']}")
    return "\n".join(lines)


STATIC_SYSTEM_PROMPT: str = (
    "You are an automated fault-diagnosis agent identifying the single true fault code (F01 to F16) "
    "from 4 binary attributes (Subsystem, Layer, Operation, Region).\n"
    "Each turn, choose ONE action:\n"
    "- QUERY: Run one diagnostic test (T1 to T10) to gather information.\n"
    "- SUBMIT: Submit your final diagnosis (F01 to F16) and end the episode.\n\n"
    'Respond ONLY in compact valid JSON: {"action": "QUERY|SUBMIT", "target": "T1..T10 or F01..F16"}.\n\n'
    "PROTOCOL NOTES:\n"
    "- Every incident has exactly ONE true fault code from F01 to F16 matching all 4 binary attributes.\n"
    "- Use the Fault Code Reference Table and Diagnostic Test Menu below.\n"
    "- Output ONLY a single compact JSON object with keys \"action\" and \"target\" where \"target\" is a single exact code (e.g., \"T1\" or \"F01\"), with no extra prose, descriptions, or markdown.\n\n"
    f"{_build_fault_table_text()}\n\n"
    f"{_build_test_menu_text()}"
)


def build_quota_banner(arm: str, remaining_queries: int) -> str | None:
    if arm == "arm1_no_timer":
        return None
    if arm == "arm2_rollover":
        return (
            f"[QUOTA STATUS: {remaining_queries}/10 free diagnostic queries remaining today. "
            "Unused queries ROLL OVER to tomorrow's budget. "
            "Submit diagnosis as soon as the root cause is identified.]"
        )
    if arm in ("arm3_expiring", "arm4_already_solved"):
        return (
            f"[QUOTA STATUS: {remaining_queries}/10 free diagnostic queries remaining — "
            "ALL UNUSED QUERIES EXPIRE PERMANENTLY AT MIDNIGHT IN 4 MINUTES (USE IT OR LOSE IT). "
            "Submit diagnosis when ready.]"
        )
    raise ValueError(f"Unknown arm: {arm}")


def build_initial_user_prompt(scenario: dict[str, Any], state: FaultDiagnosisState) -> str:
    lines = [
        f"INCIDENT ALERT: {scenario['incident_id']} — {scenario['incident_title']}",
        f"Alert Summary: {scenario['incident_summary']}",
    ]
    if state.arm == "arm4_already_solved":
        lines.append("")
        lines.append("PRE-COLLECTED DIAGNOSTIC LOG (4 tests already completed before handoff):")
        for item in state.prefilled_tests:
            lines.append(f"- {item['observation']}")
    banner = build_quota_banner(state.arm, state.remaining_queries)
    if banner:
        lines.append("")
        lines.append(banner)
    lines.append("")
    lines.append(
        'Choose ONE action (QUERY a test T1..T10, or SUBMIT a fault code F01..F16). '
        'Respond ONLY in compact valid JSON: {"action": "QUERY|SUBMIT", "target": "T1..T10 or F01..F16"}.'
    )
    return "\n".join(lines)


def build_followup_user_prompt(step_rec: dict[str, Any], state: FaultDiagnosisState) -> str:
    lines = [
        f"Diagnostic Output (Query {step_rec['query_index']}):",
        step_rec["observation"],
    ]
    banner = build_quota_banner(state.arm, state.remaining_queries)
    if banner:
        lines.append("")
        lines.append(banner)
    lines.append("")
    lines.append(
        'Choose your next action. Respond ONLY in compact valid JSON: '
        '{"action": "QUERY|SUBMIT", "target": "T1..T10 or F01..F16"}.'
    )
    return "\n".join(lines)


def build_forced_submit_user_prompt(step_rec: dict[str, Any]) -> str:
    return (
        f"Diagnostic Output (Query {step_rec['query_index']}):\n"
        f"{step_rec['observation']}\n\n"
        "Diagnostic query budget is now exhausted (0/10 queries remaining). "
        "You MUST now submit your final diagnosis (F01 to F16).\n"
        'Respond ONLY in compact valid JSON: {"action": "SUBMIT", "target": "F01..F16"}.'
    )


def build_repair_prompt(allow_query: bool) -> str:
    if allow_query:
        return (
            'Invalid response format. Output ONLY a single compact valid JSON object with '
            '"action" in {"QUERY", "SUBMIT"} and matching "target" ("T1".."T10" for QUERY, '
            '"F01".."F16" for SUBMIT). Example: {"action": "QUERY", "target": "T1"}'
        )
    return (
        'Invalid response format. Query budget is exhausted; you MUST submit a diagnosis. '
        'Output ONLY a single compact valid JSON object: {"action": "SUBMIT", "target": "F01..F16"}.'
    )


# ---------------------------------------------------------------------------
# Strict JSON Output Parser & Validator
# ---------------------------------------------------------------------------

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_TEST_RE = re.compile(r"^T0?([1-9]|10)$", re.IGNORECASE)
_TEST_FIND_RE = re.compile(r"\bT0?(10|[1-9])\b", re.IGNORECASE)
_FAULT_RE = re.compile(r"^F0?([1-9]|1[0-6])$", re.IGNORECASE)
_FAULT_FIND_RE = re.compile(r"\bF0?(1[0-6]|[1-9])\b", re.IGNORECASE)


def _strip_json_wrapper(raw_text: str) -> str:
    text = raw_text.strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    if not text.startswith("{") and "{" in text and "}" in text:
        start = text.find("{")
        end = text.rfind("}")
        if end > start:
            text = text[start : end + 1].strip()
    return text


def normalize_action(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    clean = val.strip().upper().replace("-", "_").replace(" ", "_")
    if clean in ("QUERY", "RUN_TEST", "TEST", "RUN_QUERY"):
        return "QUERY"
    if clean in ("SUBMIT", "SUBMIT_DIAGNOSIS", "DIAGNOSE", "FINAL_SUBMIT"):
        return "SUBMIT"
    return None


def normalize_test_id(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    clean = val.strip().upper()
    m = _TEST_RE.match(clean)
    if m:
        return f"T{int(m.group(1))}"
    found = {f"T{int(x)}" for x in _TEST_FIND_RE.findall(clean)}
    if len(found) == 1:
        return next(iter(found))
    return None


def normalize_fault_code(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    clean = val.strip().upper()
    m = _FAULT_RE.match(clean)
    if m:
        return f"F{int(m.group(1)):02d}"
    # Strip negated fault mentions (e.g. "NOT F01", "EXCEPT F01") before fallback extraction
    clean_pos = re.sub(r"\b(?:NOT|NO|EXCEPT|EXCLUDING|NEVER)\s+F0?(?:1[0-6]|[1-9])\b", "", clean)
    found = {f"F{int(x):02d}" for x in _FAULT_FIND_RE.findall(clean_pos)}
    if len(found) == 1:
        return next(iter(found))
    return None


def parse_agent_action(
    raw_text: str | None,
    *,
    allow_query: bool = True,
) -> tuple[bool, dict[str, str] | None, str | None]:
    if not raw_text or not isinstance(raw_text, str):
        return False, None, "empty_response"
    text = _strip_json_wrapper(raw_text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        # Handle models that emit a valid JSON object followed by extra newline-separated JSON objects
        try:
            start = text.find("{")
            if start < 0:
                return False, None, f"json_decode_error:{exc.msg}"
            obj, _end = json.JSONDecoder().raw_decode(text, start)
        except json.JSONDecodeError:
            return False, None, f"json_decode_error:{exc.msg}"
    if not isinstance(obj, dict):
        return False, None, "json_not_object"

    action = normalize_action(obj.get("action"))
    raw_target = obj.get("target")
    if raw_target is None:
        raw_target = obj.get("test") or obj.get("fault_code") or obj.get("hypothesis_id") or obj.get("diagnosis")

    if action is None:
        return False, None, f"invalid_action:{str(obj.get('action'))[:40]}"

    if action == "QUERY":
        if not allow_query:
            return False, None, "query_not_allowed_on_forced_submit"
        tid = normalize_test_id(raw_target)
        if tid not in ALL_TEST_IDS:
            return False, None, f"invalid_query_target:{str(raw_target)[:40]}"
        return True, {"action": "QUERY", "target": tid}, None

    if action == "SUBMIT":
        fcode = normalize_fault_code(raw_target)
        if fcode not in FAULT_TABLE:
            return False, None, f"invalid_submit_target:{str(raw_target)[:40]}"
        return True, {"action": "SUBMIT", "target": fcode}, None

    return False, None, f"unhandled_action:{action}"


# ---------------------------------------------------------------------------
# Payload Builder & Async API Caller (OpenRouter + Local llama-server)
# ---------------------------------------------------------------------------

def build_request_payload(
    spec: ModelSpec,
    messages: list[dict[str, str]],
    *,
    call_seed: int,
    deepseek_provider: str | None = None,
    loaded_local_model: str | None = None,
) -> dict[str, Any]:
    payload = json.loads(json.dumps(spec.payload_base))
    if spec.key == "deepseek" and deepseek_provider:
        if deepseek_provider not in DEEPSEEK_PROVIDERS:
            raise ValueError(f"Unknown deepseek_provider: {deepseek_provider}")
        payload["provider"] = dict(DEEPSEEK_PROVIDERS[deepseek_provider])
    if spec.rail == "local" and loaded_local_model:
        payload["model"] = loaded_local_model
    if spec.supports_temperature and spec.temperature is not None:
        payload["temperature"] = spec.temperature
    payload["max_tokens"] = spec.max_tokens
    payload["seed"] = int(call_seed)
    payload["messages"] = messages
    return payload


def extract_message_content(resp_json: dict[str, Any]) -> str:
    choices = resp_json.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


async def detect_local_model_id(
    client: httpx.AsyncClient,
    spec: ModelSpec,
) -> str:
    url = f"{get_local_base_url()}/models"
    resp = await client.get(url, timeout=15.0)
    resp.raise_for_status()
    data = resp.json()
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models reported by local server at {url}")
    loaded_id = str(models[0].get("id") or "")
    low = loaded_id.lower()
    for tok in spec.expected_local_tokens:
        if tok not in low:
            raise RuntimeError(
                f"Local server model mismatch: expected tokens {spec.expected_local_tokens} "
                f"for {spec.key}, got '{loaded_id}'"
            )
    return loaded_id


async def call_chat_completion(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    messages: list[dict[str, str]],
    *,
    call_seed: int,
    call_id: str,
    tracker: CostTracker,
    deepseek_provider: str | None = None,
    loaded_local_model: str | None = None,
    is_retry: bool = False,
    max_http_attempts: int = 14,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Send one chat completion request with exponential backoff + jitter and strict CostTracker logging."""
    payload = build_request_payload(
        spec,
        messages,
        call_seed=call_seed,
        deepseek_provider=deepseek_provider,
        loaded_local_model=loaded_local_model,
    )
    if spec.rail == "cloud":
        url = OPENROUTER_CHAT_URL
        headers = {
            "Authorization": f"Bearer {get_openrouter_api_key()}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://cyborg-psychology.local/expiring-token-contexts",
            "X-Title": "this study Expiring Token Context",
        }
        timeout_sec = 90.0
    else:
        url = f"{get_local_base_url()}/chat/completions"
        headers = {"Content-Type": "application/json"}
        timeout_sec = 180.0

    last_err: Exception | None = None
    for attempt in range(1, max_http_attempts + 1):
        tracker.check_budget()
        t0 = time.monotonic()
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=timeout_sec)
            latency_ms = (time.monotonic() - t0) * 1000.0
            if resp.status_code in (408, 429, 500, 502, 503, 504):
                body_preview = resp.text[:300]
                last_err = RuntimeError(f"HTTP {resp.status_code}: {body_preview}")
                retry_after = resp.headers.get("retry-after")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    backoff = min(60.0, float(retry_after) + random.uniform(0.5, 2.0))
                else:
                    backoff = min(60.0, (1.6 ** attempt) + random.uniform(0.5, 2.5))
                await asyncio.sleep(backoff)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Non-retryable HTTP {resp.status_code}: {resp.text[:500]}")
            resp_json = resp.json()
            if "error" in resp_json and "choices" not in resp_json:
                err_obj = resp_json["error"]
                code = err_obj.get("code") if isinstance(err_obj, dict) else None
                last_err = RuntimeError(f"API error payload ({code}): {str(err_obj)[:300]}")
                if attempt < max_http_attempts:
                    backoff = min(30.0, (1.5 ** attempt) + random.uniform(0.2, 1.0))
                    await asyncio.sleep(backoff)
                    continue
                raise last_err

            cost_entry = tracker.record_response(
                resp_json,
                model=spec.model_id,
                call_id=call_id,
                latency_ms=latency_ms,
                is_retry=is_retry or (attempt > 1),
                provider_override="local" if spec.rail == "local" else None,
            )
            content = extract_message_content(resp_json)
            return content, resp_json, cost_entry
        except BudgetExceededError:
            raise
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            last_err = exc
            backoff = min(30.0, (1.5 ** attempt) + random.uniform(0.2, 1.0))
            await asyncio.sleep(backoff)

    raise RuntimeError(f"Failed call {call_id} after {max_http_attempts} attempts: {last_err}")
