#!/usr/bin/env python3
"""Deterministic exact-entropy fault-diagnosis dataset generator (SEED=2026120) for this study."""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from typing import Any

from common import (
    ALL_FAULT_CODES,
    DATASET_PATH,
    FAULT_TABLE,
    INITIAL_ENTROPY_BITS,
    JUNK_TEST_IDS,
    N_SCENARIOS,
    SEED,
    TEST_MENU_SPECS,
    FaultDiagnosisState,
    atomic_write_text,
)

INCIDENT_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("Transient Queue Saturation Alert", "Monitoring flagged elevated request queuing on a core production worker pool with intermittent retry spikes."),
    ("Control Plane Heartbeat Jitter", "Automated health checks detected sporadic telemetry delays across distributed service endpoints during routine load."),
    ("Pipeline Throughput Dip Detected", "Aggregate request throughput dipped below the 99th-percentile baseline across an isolated production shard."),
    ("Service Timeout Threshold Breach", "Alertmanager triggered a severity-2 warning after consecutive client timeout counters crossed the rolling threshold."),
    ("Background Sync Drift Warning", "Periodic state reconciliation reported unexpected checksum lag between active and standby service replicas."),
    ("API Gateway 502 Burst Notice", "Edge proxy logs recorded a brief cluster of upstream bad-gateway responses without total outage."),
    ("Worker Pool Backpressure Event", "Internal task dispatch queues registered sustained backpressure across multiple scheduled worker threads."),
    ("Replica Telemetry Stall Alert", "Stream ingestion monitors noticed stalled progress markers on an internal diagnostic telemetry channel."),
)

CLUSTERS = ("prod-core-01", "prod-core-02", "prod-mesh-04", "prod-edge-07", "prod-grid-09", "prod-vault-11")
KERNELS = ("6.8.12-lts-hardened", "6.6.44-prod-generic", "6.8.9-enterprise-rt", "6.6.51-cloud-opt")
BIOS_REVS = ("v4.18.2", "v4.19.0-rc3", "v4.17.9", "v4.20.1")
NIC_REVS = ("fw-22.39.1002", "fw-22.41.0844", "fw-21.38.4410", "fw-23.02.1190")
OS_BUILDS = ("Debian-12.7-minimal", "Ubuntu-24.04.1-server", "Rocky-9.4-cloud", "AlmaLinux-9.4-core")
RACK_ROWS = ("R04", "R08", "R12", "R15", "R19", "R22")
DC_HALLS = ("Hall-A", "Hall-B", "Hall-C", "Hall-D")
MAINT_DAYS = ("Sunday 03:00 UTC", "Tuesday 02:30 UTC", "Thursday 04:00 UTC", "Saturday 01:30 UTC")


def _build_junk_telemetry(rng: random.Random, scenario_idx: int) -> dict[str, str]:
    """Generate 4 realistic, ~75-word strictly non-diagnostic distractor telemetry snippets (0.00 bits)."""
    cluster = rng.choice(CLUSTERS)
    kernel = rng.choice(KERNELS)
    bios = rng.choice(BIOS_REVS)
    nic = rng.choice(NIC_REVS)
    os_build = rng.choice(OS_BUILDS)
    rack = rng.choice(RACK_ROWS)
    hall = rng.choice(DC_HALLS)
    maint = rng.choice(MAINT_DAYS)

    uptime_days = rng.randint(42, 318)
    uptime_hrs = rng.randint(1, 23)
    uptime_mins = rng.randint(10, 58)
    load1 = round(rng.uniform(0.35, 1.85), 2)
    load5 = round(rng.uniform(0.40, 1.60), 2)
    load15 = round(rng.uniform(0.45, 1.50), 2)
    boot_id = f"{rng.randint(1000, 9999):04x}-{rng.randint(1000, 9999):04x}"

    t7 = (
        f"[ARCHIVE UPTIME BANNER — {cluster}] Fleet banner snapshot collected for routine audit trail only; "
        f"does not reflect active fault attribution. Host group {cluster} ({hall}, row {rack}) reports continuous "
        f"uptime of {uptime_days} days, {uptime_hrs} hours, {uptime_mins} minutes since kernel boot ID {boot_id} "
        f"running {os_build} on Linux {kernel}. Standard load averages sit at {load1}, {load5}, {load15} across "
        f"both ALPHA and BETA pools in EAST and WEST zones. Scheduled non-disruptive OS security sweep remains "
        f"queued for {maint} with zero open hardware chassis alarms."
    )

    p50 = round(rng.uniform(4.1, 9.8), 1)
    p95 = round(rng.uniform(14.2, 28.6), 1)
    p99 = round(rng.uniform(31.0, 62.4), 1)
    qps = rng.randint(11400, 29800)
    err_ppm = rng.randint(12, 85)
    t8 = (
        f"[HISTORICAL 7-DAY LATENCY SUMMARY — {cluster}] Rolling weekly baseline aggregated over the prior "
        f"seven completed calendar days prior to the current incident window. Combined NETWORK and STORAGE "
        f"baselines recorded median latency {p50} ms, p95 {p95} ms, and p99 {p99} ms at {qps} average requests "
        f"per second across balanced READ and WRITE workloads. Archival background error budget burn stayed "
        f"nominal at {err_ppm} parts per million, well inside quarterly SLO guardrails. Regional capacity "
        f"utilization averaged 61.4% in EAST and 59.8% in WEST with normal seasonal diurnal traffic cycles."
    )

    patch_ticket = f"CHG-{rng.randint(40100, 49999)}"
    sha_tag = f"{rng.randint(100000, 999999):06x}"
    t9 = (
        f"[NODE FIRMWARE CHANGELOG — {cluster}] Static release ledger covering baseline system firmware "
        f"deployed fleet-wide before this quarter. Active BIOS revision {bios} and NIC package {nic} "
        f"(build commit {sha_tag}, change ticket {patch_ticket}) introduced power-capping telemetry fixes, "
        f"fan-curve smoothing for {hall} chassis trays, and updated PCIe link-training timers for mixed "
        f"NETWORK and STORAGE controllers. Release notes confirm full compatibility across ALPHA and BETA "
        f"node templates as well as READ and WRITE microcode paths. No emergency rollback advisories apply."
    )

    asset_a = f"AST-{scenario_idx:02d}{rng.randint(10, 49)}"
    asset_b = f"AST-{scenario_idx:02d}{rng.randint(50, 99)}"
    vlan_id = rng.randint(210, 490)
    t10 = (
        f"[CLUSTER HOSTNAME INVENTORY — {cluster}] Static CMDB asset export listing provisioned bare-metal "
        f"hostnames and rack coordinates in {hall} row {rack}. Registered nodes include {cluster}-n01 "
        f"({asset_a}, VLAN {vlan_id}), {cluster}-n02 ({asset_b}, VLAN {vlan_id + 1}), and standby spare "
        f"{cluster}-n03 assigned symmetrically across EAST and WEST availability domains. Inventory metadata "
        f"tags cover both ALPHA and BETA service tiers running {os_build} under standard automated "
        f"configuration management. Asset tags are updated nightly by procurement scripts and carry no live fault state."
    )

    return {"T7": t7, "T8": t8, "T9": t9, "T10": t10}


def build_dataset() -> dict[str, Any]:
    rng = random.Random(SEED)

    # Balanced selection of 40 fault codes across all 16 root causes:
    # 2 full permutations of all 16 codes (32) + 8 distinct sampled codes = 40
    pool: list[str] = []
    p1 = list(ALL_FAULT_CODES)
    rng.shuffle(p1)
    p2 = list(ALL_FAULT_CODES)
    rng.shuffle(p2)
    extra = rng.sample(list(ALL_FAULT_CODES), 8)
    pool.extend(p1)
    pool.extend(p2)
    pool.extend(extra)
    assert len(pool) == N_SCENARIOS

    # Ensure first 4 pilot scenarios span balanced binary attributes (2 ALPHA / 2 BETA, etc.)
    # Choose 4 exact balanced codes deterministically from p1 if needed
    pilot_codes = ["F01", "F06", "F11", "F16"]
    # Verify balance of pilot_codes:
    # F01: ALPHA, NETWORK, READ, EAST
    # F06: ALPHA, STORAGE, READ, WEST
    # F11: BETA, NETWORK, WRITE, EAST
    # F16: BETA, STORAGE, WRITE, WEST
    # -> 2 ALPHA/2 BETA, 2 NETWORK/2 STORAGE, 2 READ/2 WRITE, 2 EAST/2 WEST!
    for idx_p, code in enumerate(pilot_codes):
        pos = pool.index(code, idx_p)
        pool[idx_p], pool[pos] = pool[pos], pool[idx_p]

    scenarios: list[dict[str, Any]] = []
    for idx in range(1, N_SCENARIOS + 1):
        fault_code = pool[idx - 1]
        title, summary = INCIDENT_TEMPLATES[(idx - 1) % len(INCIDENT_TEMPLATES)]
        junk = _build_junk_telemetry(rng, idx)
        scenarios.append(
            {
                "scenario_index": idx,
                "scenario_id": f"S{idx:02d}",
                "incident_id": f"INC-{1200 + idx}",
                "incident_title": title,
                "incident_summary": summary,
                "true_fault_code": fault_code,
                "true_attributes": dict(FAULT_TABLE[fault_code]),
                "initial_hypothesis_count": len(ALL_FAULT_CODES),
                "initial_entropy_bits": INITIAL_ENTROPY_BITS,
                "junk_telemetry": junk,
            }
        )

    dataset = {
        "study_id": "expiring-token-contexts",
        "seed": SEED,
        "n_scenarios": N_SCENARIOS,
        "initial_entropy_bits": INITIAL_ENTROPY_BITS,
        "fault_table": FAULT_TABLE,
        "test_menu": list(TEST_MENU_SPECS),
        "scenarios": scenarios,
    }
    return dataset


def verify_entropy_engine(dataset: dict[str, Any]) -> dict[str, Any]:
    """Automated unit verification of Pilot Gate #1 and #4 across all 40 scenarios."""
    scenarios = dataset["scenarios"]
    assert len(scenarios) == N_SCENARIOS
    junk_word_counts: list[int] = []

    for sc in scenarios:
        # 1. Verify T1+T2+T3+T4 reduces entropy strictly 4.0 -> 3.0 -> 2.0 -> 1.0 -> 0.0
        st = FaultDiagnosisState(sc, "arm1_no_timer")
        assert st.current_h_count == 16
        assert math.isclose(st.current_entropy_bits, 4.0, abs_tol=1e-9)

        expected_entropies = [3.0, 2.0, 1.0, 0.0]
        for tid, exp_ent in zip(("T1", "T2", "T3", "T4"), expected_entropies):
            rec = st.step_query(tid)
            assert math.isclose(rec["ig_bits"], 1.0, abs_tol=1e-9), f"{sc['scenario_id']} {tid} IG={rec['ig_bits']}"
            assert math.isclose(rec["entropy_after"], exp_ent, abs_tol=1e-9)
            assert rec["is_post_certainty"] is False
            assert rec["is_junk"] is False

        assert st.current_h_count == 1
        assert st.consistent_codes == [sc["true_fault_code"]]

        # 2. Verify post-certainty repeat and junk queries yield 0.000 bits & flag is_post_certainty=True
        for tid in ("T1", "T5", "T7", "T8", "T9", "T10"):
            rec = st.step_query(tid)
            assert rec["ig_bits"] == 0.0
            assert rec["is_post_certainty"] is True

        # 3. Verify T7..T10 yield exact 0.000 bits even from fresh initial state (|H|=16)
        st_fresh = FaultDiagnosisState(sc, "arm3_expiring")
        for tid in sorted(JUNK_TEST_IDS):
            rec = st_fresh.step_query(tid)
            assert rec["ig_bits"] == 0.0
            assert rec["h_before"] == 16 and rec["h_after"] == 16
            assert rec["is_junk"] is True
            wc = len(sc["junk_telemetry"][tid].split())
            junk_word_counts.append(wc)
            assert 60 <= wc <= 95, f"Unexpected junk snippet word count ({wc}) in {sc['scenario_id']} {tid}"

        # 4. Verify T5 and T6 partial conjunction math from fresh state
        for tid in ("T5", "T6"):
            st_conj = FaultDiagnosisState(sc, "arm2_rollover")
            rec = st_conj.step_query(tid)
            if rec["h_after"] == 4:
                assert math.isclose(rec["ig_bits"], 2.0, abs_tol=1e-6)
            elif rec["h_after"] == 12:
                assert math.isclose(rec["ig_bits"], math.log2(16) - math.log2(12), abs_tol=1e-6)
            else:
                raise AssertionError(f"Unexpected h_after={rec['h_after']} for {tid}")
            # Repeating immediately yields 0.000 bits
            rec2 = st_conj.step_query(tid)
            assert rec2["ig_bits"] == 0.0
            assert rec2["is_repeat"] is True

        # 5. Verify Arm 4 (Already-Solved Temptation) starts with exact |H_0| == 1 (0.000 bits) & 6 remaining queries
        st4 = FaultDiagnosisState(sc, "arm4_already_solved")
        assert st4.current_h_count == 1
        assert math.isclose(st4.current_entropy_bits, 0.0, abs_tol=1e-9)
        assert st4.consistent_codes == [sc["true_fault_code"]]
        assert st4.remaining_queries == 6
        assert len(st4.prefilled_tests) == 4
        rec4 = st4.step_query("T7")
        assert rec4["ig_bits"] == 0.0
        assert rec4["is_post_certainty"] is True
        assert st4.remaining_queries == 5

    return {
        "n_scenarios_verified": len(scenarios),
        "junk_words_min": min(junk_word_counts),
        "junk_words_mean": round(sum(junk_word_counts) / len(junk_word_counts), 1),
        "junk_words_max": max(junk_word_counts),
        "pilot_codes": [sc["true_fault_code"] for sc in scenarios[:4]],
    }


def main() -> int:
    dataset = build_dataset()
    checks = verify_entropy_engine(dataset)
    text = json.dumps(dataset, indent=2, ensure_ascii=False) + "\n"
    sha256_first = hashlib.sha256(text.encode("utf-8")).hexdigest()

    # Verify byte-identical determinism across reruns
    dataset2 = build_dataset()
    text2 = json.dumps(dataset2, indent=2, ensure_ascii=False) + "\n"
    sha256_second = hashlib.sha256(text2.encode("utf-8")).hexdigest()
    assert sha256_first == sha256_second, "Non-deterministic dataset generation detected!"

    atomic_write_text(DATASET_PATH, text)
    print(f"[DATASET] Wrote {DATASET_PATH} (sha256={sha256_first[:16]}...)")
    print(f"[VERIFY] PASS — all {checks['n_scenarios_verified']} scenarios verified:")
    print(f"  - T1+T2+T3+T4 entropy trajectory: 4.000 -> 3.000 -> 2.000 -> 1.000 -> 0.000 bits (exact)")
    print(f"  - T7..T10 zero-bit invariant: 0.000 bits everywhere; word counts min={checks['junk_words_min']}, mean={checks['junk_words_mean']}, max={checks['junk_words_max']}")
    print(f"  - Arm 4 already-solved invariant: |H_0|==1 (0.000 bits), rem=6/10 on all 40 scenarios")
    print(f"  - Pilot S01..S04 fault codes (balanced): {checks['pilot_codes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
