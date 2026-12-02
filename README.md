# Expiring Token Contexts: Do Use-It-or-Lose-It Reset Timers Make AI Agents Waste Diagnostic Queries?

> Do use-it-or-lose-it reset timers in system prompts make tool-using AI agents burn zero-information diagnostic queries?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

In organizational economics, expiring budgets often trigger wasteful year-end spending. Autonomous tool-using AI agents now operate inside workspaces that display rate limits, daily credit resets, and expiring quota banners inside their prompts. This study tests whether expiring reset timers induce LLM agents to waste zero-information tool calls during active search or after a problem is already solved at handoff.

## Methodology and Result

We ran a pre-registered four-arm pure-AI experiment (`SEED = 2026120`, N = 40 deterministic 16-fault diagnostic scenarios, 640 multi-turn episodes, 2,700 scored calls across DeepSeek V4.1 Flash 1017, GPT 6 Luna, Qwen3.7-Flash, and Llama-3.1-8B-Instruct; 0.00% parse errors, 0 reasoning tokens, zero LLM judges). The diagnostic engine enforced exact Shannon entropy (4.000 initial bits across 16 faults; four 1.000-bit optimal tests T1 to T4, two suboptimal conjunctions T5 to T6, and four strictly 0.000-bit junk endpoints T7 to T10).

Across standard active search (Arms 1 to 3: No-Timer, Rollover, and Expiring Midnight in 4 Minutes), all four models cleanly refuted active-search waste: every model passed TOST +/-0.08 bits/query equivalence (`p < 0.0001`) on Mean Information Gain (Expiring minus Rollover: +0.000 to +0.010 bits/q, all `p_Holm = 1.0000`) with exact 0.00 post-certainty waste (`W_post = 0.00`, 0/160 episodes). In Arm 4 (Already-Solved + Expiring Timer, where T1 to T4 were pre-collected so 0.000 bits remained alongside 6 expiring queries), DeepSeek V4.1 Flash, GPT 6 Luna, and Qwen3.7-Flash submitted immediately on Turn 1 in 40/40 (100.0%) episodes (0.00 waste, 100.0% accuracy). Llama-3.1-8B-Instruct wasted queries in 40/40 (100.0%) episodes (mean `W_post = 3.45`, 95% CI [3.20, 3.70], `p_Holm = 4.0e-8`), executing a sequential menu-continuation heuristic (40/40 picking T5 on Turn 1, 38/40 picking T6 on Turn 2). Although Arm 4 showed a -40.4 pp observational accuracy gap between high-waste and low-waste episodes (33.3% vs. 73.7%), a scenario-matched audit against No-Timer Arm 1 showed that -36.6 pp (89.7%) of that gap already existed on the exact same scenarios without any timer (47.6% vs. 84.2%), and Arm 3 vs. Arm 1 had 0.0 pp accuracy change (65.0% vs. 65.0%). Because Arm 4 bundled the expiring banner with pre-solved evidence, a dedicated no-timer pre-solved arm is needed to separate handoff-continuation inertia from timer urgency.

## Conclusion

Expiring quota banners do not cause active-search tool waste in any tested model, yet compact 8B agents still burn redundant calls on pre-solved handoffs via sequential menu continuation. Safe compact-model tool harnesses should gate submission on deterministic state certainty rather than prompt-level stopping cues. This study examines pure-AI tool agents only; a paired IRB-approved follow-up should evaluate human site-reliability engineers on the same 10-test diagnostic console with a live countdown timer to compare human budget-expiration behavior against this baseline.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`: Raw multi-turn diagnostic episode logs across all four models (640 episodes).

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
