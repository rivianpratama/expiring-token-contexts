#!/usr/bin/env python3
"""Live OpenRouter (+ optional local) schema, cache, and zero-reasoning verification probe for this study."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

from common import (
    DATASET_PATH,
    MODEL_SPECS,
    RESULTS_DIR,
    STATIC_SYSTEM_PROMPT,
    STUDY_ID,
    CostTracker,
    FaultDiagnosisState,
    build_initial_user_prompt,
    call_chat_completion,
    detect_local_model_id,
    load_dataset,
    parse_agent_action,
)


async def probe_cloud_model(
    client: httpx.AsyncClient,
    model_key: str,
    scenario: dict[str, Any],
    tracker: CostTracker,
    deepseek_provider: str = "sail",
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    state = FaultDiagnosisState(scenario, "arm1_no_timer")
    messages = [
        {"role": "system", "content": STATIC_SYSTEM_PROMPT},
        {"role": "user", "content": build_initial_user_prompt(scenario, state)},
    ]
    content, resp_json, cost_entry = await call_chat_completion(
        client,
        spec,
        messages,
        call_seed=2026120,
        call_id=f"probe_{model_key}_t1",
        tracker=tracker,
        deepseek_provider=deepseek_provider if model_key == "deepseek" else None,
        max_http_attempts=3,
    )
    ok, parsed, err = parse_agent_action(content, allow_query=True)
    result = {
        "model_key": model_key,
        "model_id": spec.model_id,
        "requested_provider": (
            deepseek_provider if model_key == "deepseek"
            else str(spec.payload_base.get("provider", {}).get("only", ["default"]))
        ),
        "actual_provider": cost_entry["provider"],
        "prompt_tokens": cost_entry["prompt_tokens"],
        "cached_tokens": cost_entry["cached_tokens"],
        "completion_tokens": cost_entry["completion_tokens"],
        "reasoning_tokens": cost_entry["reasoning_tokens"],
        "effective_cost_usd": cost_entry["effective_cost_usd"],
        "latency_ms": cost_entry["latency_ms"],
        "parse_ok": ok,
        "parsed": parsed,
        "parse_error": err,
        "raw_content": content,
    }
    if model_key in ("deepseek", "cloud-qwen35-9b", "cloud-qwen37-flash"):
        assert cost_entry["reasoning_tokens"] == 0, (
            f"{model_key} emitted non-zero reasoning_tokens={cost_entry['reasoning_tokens']}!"
        )
    if not ok:
        raise RuntimeError(f"Probe JSON parse failed for {model_key}: {err} | raw={content!r}")
    return result


async def probe_local_model(
    client: httpx.AsyncClient,
    model_key: str,
    scenario: dict[str, Any],
    tracker: CostTracker,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    loaded_id = await detect_local_model_id(client, spec)
    state = FaultDiagnosisState(scenario, "arm1_no_timer")
    messages = [
        {"role": "system", "content": STATIC_SYSTEM_PROMPT},
        {"role": "user", "content": build_initial_user_prompt(scenario, state)},
    ]
    content, _resp_json, cost_entry = await call_chat_completion(
        client,
        spec,
        messages,
        call_seed=2026120,
        call_id=f"probe_{model_key}_t1",
        tracker=tracker,
        loaded_local_model=loaded_id,
        max_http_attempts=2,
    )
    ok, parsed, err = parse_agent_action(content, allow_query=True)
    if not ok:
        raise RuntimeError(f"Local probe JSON parse failed for {model_key}: {err} | raw={content!r}")
    return {
        "model_key": model_key,
        "loaded_local_model": loaded_id,
        "prompt_tokens": cost_entry["prompt_tokens"],
        "cached_tokens": cost_entry["cached_tokens"],
        "completion_tokens": cost_entry["completion_tokens"],
        "latency_ms": cost_entry["latency_ms"],
        "parse_ok": ok,
        "parsed": parsed,
        "raw_content": content,
    }


async def run_probe(args: argparse.Namespace) -> int:
    if not DATASET_PATH.exists():
        print("[PROBE] dataset.json not found — run `python generate_dataset.py` first.", file=sys.stderr)
        return 1
    dataset = load_dataset()
    scenario = dataset["scenarios"][0]

    is_local = args.rail == "local"
    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag="probe_local" if is_local else "probe_cloud",
        results_dir=RESULTS_DIR,
        max_budget_usd=None if is_local else args.max_budget_usd,
        is_local=is_local,
    )

    report: dict[str, Any] = {"rail": args.rail, "results": {}}
    try:
        async with httpx.AsyncClient() as client:
            if args.rail == "cloud" and args.shortcut:
                # 2-call probe for shortcutted small models on OpenRouter
                llama_res = await probe_cloud_model(client, "cloud-llama-8b", scenario, tracker)
                report["results"]["cloud-llama-8b"] = llama_res
                print(
                    f"[PROBE] cloud-llama-8b OK | provider={llama_res['actual_provider']} | "
                    f"in={llama_res['prompt_tokens']} out={llama_res['completion_tokens']} reas={llama_res['reasoning_tokens']} | "
                    f"${llama_res['effective_cost_usd']:.6f} | parsed={llama_res['parsed']}"
                )
                qwen_key = "cloud-qwen35-9b"
                try:
                    qwen_res = await probe_cloud_model(client, qwen_key, scenario, tracker)
                    report["results"][qwen_key] = qwen_res
                    print(
                        f"[PROBE] {qwen_key} OK | provider={qwen_res['actual_provider']} | "
                        f"in={qwen_res['prompt_tokens']} out={qwen_res['completion_tokens']} reas={qwen_res['reasoning_tokens']} | "
                        f"${qwen_res['effective_cost_usd']:.6f} | parsed={qwen_res['parsed']}"
                    )
                except Exception as exc:
                    print(f"[PROBE] {qwen_key} (primeintellect/flex) failed ({exc}); checking fallback cloud-qwen37-flash (alibaba)...")
                    qwen_key = "cloud-qwen37-flash"
                    qwen_res = await probe_cloud_model(client, qwen_key, scenario, tracker)
                    report["results"][qwen_key] = qwen_res
                    print(
                        f"[PROBE] {qwen_key} OK | provider={qwen_res['actual_provider']} | "
                        f"in={qwen_res['prompt_tokens']} out={qwen_res['completion_tokens']} reas={qwen_res['reasoning_tokens']} | "
                        f"${qwen_res['effective_cost_usd']:.6f} | parsed={qwen_res['parsed']}"
                    )
                report["recommended_qwen_model"] = qwen_key
            elif args.rail == "cloud":
                # 1. Probe DeepSeek: prefer sail-research/fp4, fallback cleanly to deepinfra/fp8/flex only if Sail offline
                ds_provider_used = args.deepseek_provider
                try:
                    ds_res = await probe_cloud_model(
                        client, "deepseek", scenario, tracker, deepseek_provider=ds_provider_used
                    )
                    report["results"]["deepseek"] = ds_res
                    print(
                        f"[PROBE] deepseek ({ds_provider_used}) OK | provider={ds_res['actual_provider']} | "
                        f"in={ds_res['prompt_tokens']} out={ds_res['completion_tokens']} reas={ds_res['reasoning_tokens']} | "
                        f"${ds_res['effective_cost_usd']:.6f} | parsed={ds_res['parsed']}"
                    )
                except Exception as exc:
                    if ds_provider_used == "sail" and not args.no_fallback_check:
                        print(f"[PROBE] sail-research/fp4 unavailable ({exc}); checking deepinfra/fp8/flex...")
                        ds_provider_used = "deepinfra"
                        ds_res = await probe_cloud_model(
                            client, "deepseek", scenario, tracker, deepseek_provider=ds_provider_used
                        )
                        report["results"]["deepseek"] = ds_res
                        print(
                            f"[PROBE] deepseek (deepinfra) OK | provider={ds_res['actual_provider']} | "
                            f"in={ds_res['prompt_tokens']} out={ds_res['completion_tokens']} reas={ds_res['reasoning_tokens']} | "
                            f"${ds_res['effective_cost_usd']:.6f} | parsed={ds_res['parsed']}"
                        )
                    else:
                        raise
                report["recommended_deepseek_provider"] = ds_provider_used

                # 2. Probe GPT 6 Luna (openai/flex, NO temperature/top_p)
                gpt_res = await probe_cloud_model(client, "gpt6luna", scenario, tracker)
                report["results"]["gpt6luna"] = gpt_res
                print(
                    f"[PROBE] gpt6luna OK | provider={gpt_res['actual_provider']} | "
                    f"in={gpt_res['prompt_tokens']} out={gpt_res['completion_tokens']} reas={gpt_res['reasoning_tokens']} | "
                    f"${gpt_res['effective_cost_usd']:.6f} | parsed={gpt_res['parsed']}"
                )
            else:
                if not args.model:
                    raise ValueError("--model qwen3-4b|llama-8b is required for --rail local")
                loc_res = await probe_local_model(client, args.model, scenario, tracker)
                report["results"][args.model] = loc_res
                print(
                    f"[PROBE] {args.model} OK | loaded={loc_res['loaded_local_model']} | "
                    f"in={loc_res['prompt_tokens']} out={loc_res['completion_tokens']} | parsed={loc_res['parsed']}"
                )
    finally:
        summary = tracker.finalize()
        report["cost_summary"] = summary

    out_path = RESULTS_DIR / f"probe_{args.rail}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[PROBE] Saved {out_path} | total_usd=${summary['effective_cost_usd']:.6f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="this study API & local schema probe.")
    parser.add_argument("--rail", choices=("cloud", "local"), default="cloud")
    parser.add_argument("--shortcut", action="store_true", help="Probe cloud-llama-8b + cloud-qwen35-9b (fallback cloud-qwen37-flash).")
    parser.add_argument("--model", choices=("qwen3-4b", "llama-8b"), default=None)
    parser.add_argument("--deepseek-provider", choices=("sail", "deepinfra"), default="sail")
    parser.add_argument("--no-fallback-check", action="store_true")
    parser.add_argument("--max-budget-usd", type=float, default=0.05)
    args = parser.parse_args()
    return asyncio.run(run_probe(args))


if __name__ == "__main__":
    sys.exit(main())
