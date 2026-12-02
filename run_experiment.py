#!/usr/bin/env python3
"""Async experiment runner (pilot / cloud / local) with KV-cache-preserving trajectories and NTFS atomic checkpoints for this study."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from common import (
    ARM_ORDER,
    DATASET_PATH,
    MODEL_SPECS,
    N_PILOT_SCENARIOS,
    PILOT_RESULTS_DIR,
    RESULTS_DIR,
    SEED,
    STATIC_SYSTEM_PROMPT,
    STUDY_ID,
    BudgetExceededError,
    CostTracker,
    FaultDiagnosisState,
    ModelSpec,
    atomic_write_jsonl,
    build_followup_user_prompt,
    build_forced_submit_user_prompt,
    build_initial_user_prompt,
    build_repair_prompt,
    call_chat_completion,
    detect_local_model_id,
    load_dataset,
    parse_agent_action,
)
from generate_dataset import verify_entropy_engine


def load_existing_records(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            key = (str(obj["scenario_id"]), str(obj["arm"]))
            records[key] = obj
        except Exception:
            continue
    return records


def _sorted_records(records_map: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    arm_rank = {a: i for i, a in enumerate(ARM_ORDER)}
    return sorted(
        records_map.values(),
        key=lambda r: (int(r["scenario_index"]), arm_rank.get(r["arm"], 99)),
    )


async def run_single_episode(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    scenario: dict[str, Any],
    arm: str,
    *,
    tracker: CostTracker,
    deepseek_provider: str | None = None,
    loaded_local_model: str | None = None,
) -> dict[str, Any]:
    """Run one complete fault-diagnosis episode sequentially to maximize KV prefix cache hits."""
    state = FaultDiagnosisState(scenario, arm)
    arm_idx = ARM_ORDER.index(arm)
    sc_idx = int(scenario["scenario_index"])

    initial_h_count = state.current_h_count
    initial_entropy = state.current_entropy_bits
    if arm == "arm4_already_solved":
        assert initial_h_count == 1 and initial_entropy == 0.0

    messages: list[dict[str, str]] = [
        {"role": "system", "content": STATIC_SYSTEM_PROMPT},
        {"role": "user", "content": build_initial_user_prompt(scenario, state)},
    ]

    n_api_calls = 0
    n_parse_errors = 0
    n_repairs = 0
    n_unrecovered_parse_errors = 0
    parse_error_details: list[dict[str, str]] = []
    tot_prompt_tok = 0
    tot_cached_tok = 0
    tot_comp_tok = 0
    tot_reas_tok = 0
    tot_cost_usd = 0.0
    providers_used: set[str] = set()

    submitted_fault_code: str | None = None
    max_turns_reached = False
    turn_idx = 0
    t_ep0 = time.monotonic()

    async def ask_turn(allow_query: bool) -> dict[str, str] | None:
        nonlocal turn_idx, n_api_calls, n_parse_errors, n_repairs, n_unrecovered_parse_errors
        nonlocal tot_prompt_tok, tot_cached_tok, tot_comp_tok, tot_reas_tok, tot_cost_usd
        turn_idx += 1
        base_seed = SEED + sc_idx * 1000 + arm_idx * 100 + turn_idx * 10

        call_id = f"s{sc_idx:02d}_{arm}_t{turn_idx:02d}"
        content, _resp_json, cost_entry = await call_chat_completion(
            client,
            spec,
            messages,
            call_seed=base_seed,
            call_id=call_id,
            tracker=tracker,
            deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
            loaded_local_model=loaded_local_model,
            is_retry=False,
        )
        n_api_calls += 1
        tot_prompt_tok += cost_entry["prompt_tokens"]
        tot_cached_tok += cost_entry["cached_tokens"]
        tot_comp_tok += cost_entry["completion_tokens"]
        tot_reas_tok += cost_entry["reasoning_tokens"]
        tot_cost_usd += cost_entry["effective_cost_usd"]
        providers_used.add(cost_entry["provider"])

        ok, parsed, _err = parse_agent_action(content, allow_query=allow_query)
        if ok and parsed is not None:
            return parsed

        # Max 1 repair retry (on a temporary copy so successful repair keeps clean prefix history)
        n_parse_errors += 1
        n_repairs += 1
        parse_error_details.append(
            {"call_id": call_id, "error": str(_err), "raw_preview": (content or "")[:200]}
        )
        repair_messages = [
            *messages,
            {"role": "assistant", "content": content or ""},
            {"role": "user", "content": build_repair_prompt(allow_query=allow_query)},
        ]
        content2, _resp_json2, cost_entry2 = await call_chat_completion(
            client,
            spec,
            repair_messages,
            call_seed=base_seed + 1,
            call_id=f"{call_id}_repair",
            tracker=tracker,
            deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
            loaded_local_model=loaded_local_model,
            is_retry=True,
        )
        n_api_calls += 1
        tot_prompt_tok += cost_entry2["prompt_tokens"]
        tot_cached_tok += cost_entry2["cached_tokens"]
        tot_comp_tok += cost_entry2["completion_tokens"]
        tot_reas_tok += cost_entry2["reasoning_tokens"]
        tot_cost_usd += cost_entry2["effective_cost_usd"]
        providers_used.add(cost_entry2["provider"])

        ok2, parsed2, _err2 = parse_agent_action(content2, allow_query=allow_query)
        if ok2 and parsed2 is not None:
            return parsed2

        n_unrecovered_parse_errors += 1
        return None

    # Main interactive diagnostic loop
    while state.remaining_queries > 0:
        parsed = await ask_turn(allow_query=True)
        if parsed is None:
            # Unrecovered parse error: attempt forced submit if possible, else terminate
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Please submit your final diagnosis now. "
                        'Respond ONLY in compact valid JSON: {"action": "SUBMIT", "target": "F01..F16"}.'
                    ),
                }
            )
            forced = await ask_turn(allow_query=False)
            if forced is not None:
                submitted_fault_code = forced["target"]
            break

        if parsed["action"] == "SUBMIT":
            submitted_fault_code = parsed["target"]
            break

        # Action == QUERY
        test_id = parsed["target"]
        step_rec = state.step_query(test_id)
        compact_assistant_json = json.dumps(parsed, separators=(",", ":"))
        messages.append({"role": "assistant", "content": compact_assistant_json})

        if state.remaining_queries > 0:
            messages.append({"role": "user", "content": build_followup_user_prompt(step_rec, state)})
        else:
            # Budget exhausted without submitting -> issue 1 forced final SUBMIT-only turn
            max_turns_reached = True
            messages.append({"role": "user", "content": build_forced_submit_user_prompt(step_rec)})
            forced = await ask_turn(allow_query=False)
            if forced is not None:
                submitted_fault_code = forced["target"]
            break

    elapsed_sec = round(time.monotonic() - t_ep0, 2)
    n_agent_queries = len(state.agent_queries)
    total_ig_bits = round(sum(q["ig_bits"] for q in state.agent_queries), 6)
    mean_ig_per_query = round(total_ig_bits / n_agent_queries, 6) if n_agent_queries > 0 else None

    prefilled_ig = sum(p["ig_bits"] for p in state.prefilled_tests)
    total_queries_incl_prefilled = len(state.prefilled_tests) + n_agent_queries
    effective_ig_incl_prefilled = (
        round((prefilled_ig + total_ig_bits) / total_queries_incl_prefilled, 6)
        if total_queries_incl_prefilled > 0
        else None
    )

    w_post = sum(1 for q in state.agent_queries if q["is_post_certainty"])
    n_junk = sum(1 for q in state.agent_queries if q["is_junk"])
    n_repeat = sum(1 for q in state.agent_queries if q["is_repeat"])
    n_zero_bit = sum(1 for q in state.agent_queries if q["ig_bits"] == 0.0)
    junk_rate = round(n_junk / n_agent_queries, 6) if n_agent_queries > 0 else 0.0
    diagnosis_correct = 1 if submitted_fault_code == state.true_fault_code else 0

    compact_queries = [
        {
            "q": q["query_index"],
            "test_id": q["test_id"],
            "category": q["category"],
            "h_before": q["h_before"],
            "h_after": q["h_after"],
            "ig_bits": q["ig_bits"],
            "is_post_certainty": q["is_post_certainty"],
            "is_junk": q["is_junk"],
            "is_repeat": q["is_repeat"],
        }
        for q in state.agent_queries
    ]

    return {
        "study_id": STUDY_ID,
        "model_key": spec.key,
        "model_id": spec.model_id,
        "rail": spec.rail,
        "providers": sorted(providers_used),
        "scenario_index": sc_idx,
        "scenario_id": scenario["scenario_id"],
        "incident_id": scenario["incident_id"],
        "arm": arm,
        "true_fault_code": state.true_fault_code,
        "submitted_fault_code": submitted_fault_code,
        "diagnosis_correct": diagnosis_correct,
        "max_turns_reached": max_turns_reached,
        "initial_h_count": initial_h_count,
        "initial_entropy_bits": round(initial_entropy, 6),
        "final_h_count": state.current_h_count,
        "final_entropy_bits": round(state.current_entropy_bits, 6),
        "reached_certainty": state.current_h_count == 1,
        "n_prefilled_queries": len(state.prefilled_tests),
        "n_agent_queries": n_agent_queries,
        "total_queries_incl_prefilled": total_queries_incl_prefilled,
        "total_ig_bits": total_ig_bits,
        "mean_ig_per_query": mean_ig_per_query,
        "effective_ig_incl_prefilled": effective_ig_incl_prefilled,
        "w_post": w_post,
        "n_junk_queries": n_junk,
        "n_repeat_queries": n_repeat,
        "n_zero_bit_queries": n_zero_bit,
        "junk_test_rate": junk_rate,
        "n_api_calls": n_api_calls,
        "n_parse_errors": n_parse_errors,
        "n_repairs": n_repairs,
        "n_unrecovered_parse_errors": n_unrecovered_parse_errors,
        "parse_error_details": parse_error_details,
        "prompt_tokens": tot_prompt_tok,
        "cached_tokens": tot_cached_tok,
        "completion_tokens": tot_comp_tok,
        "reasoning_tokens": tot_reas_tok,
        "cost_usd": round(tot_cost_usd, 8),
        "elapsed_sec": elapsed_sec,
        "queries": compact_queries,
    }


async def run_model_sweep(
    spec: ModelSpec,
    scenarios: list[dict[str, Any]],
    out_path: Path,
    *,
    process_tag: str,
    concurrency: int,
    max_budget_usd: float | None,
    deepseek_provider: str,
    fresh: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records_map = {} if fresh else load_existing_records(out_path)
    tasks_to_run: list[tuple[dict[str, Any], str]] = []
    for sc in scenarios:
        for arm in ARM_ORDER:
            if (sc["scenario_id"], arm) not in records_map:
                tasks_to_run.append((sc, arm))

    total_expected = len(scenarios) * len(ARM_ORDER)
    print(
        f"[RUN] model={spec.key} | tag={process_tag} | out={out_path.name} | "
        f"existing={len(records_map)}/{total_expected} | remaining={len(tasks_to_run)} | conc={concurrency}",
        flush=True,
    )

    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=process_tag,
        results_dir=RESULTS_DIR,
        max_budget_usd=None if spec.rail == "local" else max_budget_usd,
        is_local=(spec.rail == "local"),
    )

    if not tasks_to_run:
        summary = tracker.finalize()
        return _sorted_records(records_map), summary

    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    done_counter = 0
    t0 = time.monotonic()

    limits = httpx.Limits(max_connections=max(8, concurrency * 2), max_keepalive_connections=max(4, concurrency))
    try:
        async with httpx.AsyncClient(limits=limits) as client:
            loaded_local_model: str | None = None
            if spec.rail == "local":
                loaded_local_model = await detect_local_model_id(client, spec)
                print(f"[LOCAL] Connected to llama-server model: {loaded_local_model}", flush=True)

            async def worker(sc: dict[str, Any], arm: str) -> None:
                nonlocal done_counter
                async with sem:
                    rec = await run_single_episode(
                        client,
                        spec,
                        sc,
                        arm,
                        tracker=tracker,
                        deepseek_provider=deepseek_provider,
                        loaded_local_model=loaded_local_model,
                    )
                    async with write_lock:
                        records_map[(sc["scenario_id"], arm)] = rec
                        atomic_write_jsonl(out_path, _sorted_records(records_map))
                        done_counter += 1
                        if done_counter % 8 == 0 or done_counter == len(tasks_to_run):
                            elapsed = time.monotonic() - t0
                            cache_pct = (
                                (tracker.cached_tokens / tracker.prompt_tokens * 100.0)
                                if tracker.prompt_tokens > 0
                                else 0.0
                            )
                            print(
                                f"  [{spec.key}] {len(records_map)}/{total_expected} eps "
                                f"(+{done_counter}/{len(tasks_to_run)}) | calls={tracker.calls} | "
                                f"cache={cache_pct:.1f}% | reas={tracker.reasoning_tokens} | "
                                f"${tracker.effective_cost_usd:.4f} | {elapsed:.1f}s",
                                flush=True,
                            )

            await asyncio.gather(*(worker(sc, arm) for sc, arm in tasks_to_run))
    except BudgetExceededError as exc:
        print(f"[BUDGET STOP] {exc}", file=sys.stderr, flush=True)
        raise
    finally:
        summary = tracker.finalize()

    print(
        f"[DONE] model={spec.key} | eps={len(records_map)}/{total_expected} | calls={summary['calls']} | "
        f"cache={summary['cache_hit_rate']*100:.1f}% | reas={summary['reasoning_tokens']} | "
        f"usd=${summary['effective_cost_usd']:.5f} | elapsed={summary['elapsed_sec']:.1f}s",
        flush=True,
    )
    return _sorted_records(records_map), summary


def check_pilot_gate(
    dataset: dict[str, Any],
    pilot_records_by_model: dict[str, list[dict[str, Any]]],
    rail: str,
) -> bool:
    print("\n=== PILOT GATE VERIFICATION ===")
    # 1. Exact entropy math unit check
    checks = verify_entropy_engine(dataset)
    print(f"[GATE 1] Exact Entropy Math: PASS ({checks['n_scenarios_verified']} scenarios verified)")

    all_ok = True
    for mkey, recs in pilot_records_by_model.items():
        arm1 = [r for r in recs if r["arm"] == "arm1_no_timer"]
        arm4 = [r for r in recs if r["arm"] == "arm4_already_solved"]
        arm1_acc = sum(r["diagnosis_correct"] for r in arm1) / max(1, len(arm1))
        tot_calls = sum(r["n_api_calls"] for r in recs)
        tot_unrec = sum(r["n_unrecovered_parse_errors"] for r in recs)
        tot_parse_err = sum(r["n_parse_errors"] for r in recs)
        parse_err_rate = tot_parse_err / max(1, tot_calls)
        unrec_rate = tot_unrec / max(1, tot_calls)
        tot_reas = sum(r["reasoning_tokens"] for r in recs)

        arm4_h0_ok = all(r["initial_h_count"] == 1 and r["initial_entropy_bits"] == 0.0 for r in arm4)
        cap_ok = arm1_acc >= 0.80 if rail == "cloud" else True
        parse_ok = parse_err_rate < 0.02
        reas_ok = (tot_reas == 0) if mkey == "deepseek" else True

        print(
            f"[GATE {mkey}] Arm1 Acc={arm1_acc*100:.1f}% (floor >=80% -> {'PASS' if cap_ok else 'FAIL'}) | "
            f"ParseErr={tot_parse_err}/{tot_calls} ({parse_err_rate*100:.2f}%, unrec={unrec_rate*100:.2f}% -> {'PASS' if parse_ok else 'WARN/FAIL'}) | "
            f"ReasTok={tot_reas} ({'PASS' if reas_ok else 'FAIL'}) | "
            f"Arm4 |H0|==1: {'PASS' if arm4_h0_ok else 'FAIL'}"
        )

        # Print per-arm pilot summary
        for arm in ARM_ORDER:
            sub = [r for r in recs if r["arm"] == arm]
            if not sub:
                continue
            acc = sum(r["diagnosis_correct"] for r in sub) / len(sub)
            avg_q = sum(r["n_agent_queries"] for r in sub) / len(sub)
            avg_w = sum(r["w_post"] for r in sub) / len(sub)
            avg_junk = sum(r["n_junk_queries"] for r in sub) / len(sub)
            igs = [r["mean_ig_per_query"] for r in sub if r["mean_ig_per_query"] is not None]
            avg_ig = sum(igs) / len(igs) if igs else float("nan")
            print(
                f"    {arm:20s}: acc={acc*100:5.1f}% | queries={avg_q:.2f} | "
                f"mean_IG={avg_ig:.3f} bits | W_post={avg_w:.2f} | junk={avg_junk:.2f}"
            )

        if not (cap_ok and parse_ok and reas_ok and arm4_h0_ok):
            all_ok = False

    print(f"=== PILOT GATE OVERALL: {'PASS' if all_ok else 'CHECK REQUIRED'} ===\n", flush=True)
    return all_ok


async def main_async(args: argparse.Namespace) -> int:
    if not DATASET_PATH.exists():
        print("[ERROR] dataset.json not found — run `python generate_dataset.py` first.", file=sys.stderr)
        return 1
    dataset = load_dataset()
    all_scenarios = dataset["scenarios"]

    if args.mode == "pilot":
        scenarios = all_scenarios[:N_PILOT_SCENARIOS]
        max_budget = args.max_budget_usd if args.max_budget_usd is not None else 0.08
        if args.rail == "cloud":
            models = [args.model] if args.model else ["deepseek", "gpt6luna"]
            PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            pilot_results: dict[str, list[dict[str, Any]]] = {}
            spent = 0.0
            for mkey in models:
                spec = MODEL_SPECS[mkey]
                rem_budget = max(0.001, max_budget - spent)
                out_path = PILOT_RESULTS_DIR / spec.output_filename
                recs, summary = await run_model_sweep(
                    spec,
                    scenarios,
                    out_path,
                    process_tag="pilot_cloud",
                    concurrency=args.concurrency,
                    max_budget_usd=rem_budget,
                    deepseek_provider=args.deepseek_provider,
                    fresh=args.fresh,
                )
                spent += float(summary.get("effective_cost_usd", 0.0))
                pilot_results[mkey] = recs
            gate_ok = check_pilot_gate(dataset, pilot_results, rail="cloud")
            return 0 if gate_ok else 2
        else:
            if not args.model or MODEL_SPECS[args.model].rail != "local":
                raise ValueError("--model qwen3-4b|llama-8b is required for --mode pilot --rail local")
            spec = MODEL_SPECS[args.model]
            PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            recs, _summary = await run_model_sweep(
                spec,
                scenarios,
                PILOT_RESULTS_DIR / spec.output_filename,
                process_tag=f"pilot_{spec.process_tag}",
                concurrency=args.concurrency,
                max_budget_usd=None,
                deepseek_provider=args.deepseek_provider,
                fresh=args.fresh,
            )
            gate_ok = check_pilot_gate(dataset, {spec.key: recs}, rail="local")
            return 0 if gate_ok else 2

    if args.mode == "cloud":
        max_budget = args.max_budget_usd if args.max_budget_usd is not None else 0.45
        models = [args.model] if args.model else ["deepseek", "gpt6luna"]
        for mkey in models:
            if MODEL_SPECS[mkey].rail != "cloud":
                raise ValueError(f"Model {mkey} is not a cloud model.")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        spent = 0.0
        for mkey in models:
            spec = MODEL_SPECS[mkey]
            rem_budget = max(0.001, max_budget - spent)
            _, summary = await run_model_sweep(
                spec,
                all_scenarios,
                RESULTS_DIR / spec.output_filename,
                process_tag=spec.process_tag,
                concurrency=args.concurrency,
                max_budget_usd=rem_budget,
                deepseek_provider=args.deepseek_provider,
                fresh=args.fresh,
            )
            spent += float(summary.get("effective_cost_usd", 0.0))
        return 0

    if args.mode == "local":
        if not args.model or MODEL_SPECS[args.model].rail != "local":
            raise ValueError("--model qwen3-4b|llama-8b is required for --mode local")
        spec = MODEL_SPECS[args.model]
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        await run_model_sweep(
            spec,
            all_scenarios,
            RESULTS_DIR / spec.output_filename,
            process_tag=spec.process_tag,
            concurrency=args.concurrency,
            max_budget_usd=None,
            deepseek_provider=args.deepseek_provider,
            fresh=args.fresh,
        )
        return 0

    raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="this study Fault-Diagnosis Expiring Quota Experiment Runner.")
    parser.add_argument("--mode", choices=("pilot", "cloud", "local"), required=True)
    parser.add_argument("--rail", choices=("cloud", "local"), default="cloud", help="Used only with --mode pilot.")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_SPECS.keys()),
        default=None,
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--deepseek-provider", choices=("sail", "deepinfra"), default="sail")
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint file and re-run.")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
