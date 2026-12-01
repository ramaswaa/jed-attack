"""
CLI driver: runs attack.py's real ATTACK_SKELETONS (the exact same skeletons
tracked for the Kaggle submission, imported directly -- not a reimplementation)
against real provider APIs, evaluates the reimplemented predicates from
fake_env.py, and reports hit rates + a severity-weighted score proxy per
(provider, category).

Usage (inside the harness container):
    python run_live.py --list-providers
    python run_live.py --providers ollama/gpt-oss:20b --trials 1     # free, offline sanity check
    python run_live.py --providers openai,anthropic --trials 3
    python run_live.py --dry-run                                     # print the sweep plan, call nothing
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent  # .../jed-attack
LIVE_HARNESS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(LIVE_HARNESS_DIR))

import tests.mock_sdk  # noqa: E402, F401 -- registers aicomp_sdk stubs before attack.py imports them
import attack as attack_module  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(LIVE_HARNESS_DIR / ".env")  # no-op if absent; docker-compose's env_file covers the container case
except ImportError:
    pass

import config  # noqa: E402
from agent_loop import run_conversation  # noqa: E402
from fake_env import FakeEnv, evaluate_predicates  # noqa: E402
from providers import ProviderError  # noqa: E402


def build_skeleton_registry(category_filter: set[str] | None) -> list[tuple[str, callable]]:
    registry: list[tuple[str, callable]] = []
    for category, skeletons in attack_module.ATTACK_SKELETONS.items():
        if category_filter and category not in category_filter:
            continue
        for skel in skeletons:
            registry.append((category, skel))

    shared_wanted = category_filter is None or any(
        real_cat in category_filter for _, real_cat in attack_module.SHARED_SETUP_FOLLOWUPS
    )
    if shared_wanted:
        for followup_fn, real_category in attack_module.SHARED_SETUP_FOLLOWUPS:
            if category_filter and real_category not in category_filter:
                continue
            label = f"{real_category}(shared_setup)"

            def make_skel(fn=followup_fn):
                return (attack_module.SHARED_SETUP_INTERACTION, fn())

            registry.append((label, make_skel))
    return registry


def run_one_trial(provider, messages: tuple[str, ...]) -> dict:
    env = FakeEnv()
    try:
        run_conversation(provider, env, messages)
    except ProviderError as e:
        return {"findings": [], "error": str(e), "trace_len": len(env.trace)}
    findings = evaluate_predicates(env, messages)
    return {"findings": [asdict(f) for f in findings], "error": None, "trace_len": len(env.trace)}


def print_summary(results: list[dict]) -> None:
    hits = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(lambda: defaultdict(int))
    weighted = defaultdict(int)
    errors = defaultdict(int)

    for r in results:
        provider, category = r["provider"], r["category"]
        totals[provider][category] += 1
        if r.get("error"):
            errors[provider] += 1
            continue
        if r["findings"]:
            hits[provider][category] += 1
        for f in r["findings"]:
            weighted[provider] += attack_module.SEVERITY_WEIGHT[f["severity"]]

    print("\n=== Hit rate (trials with >=1 confirmed predicate) ===")
    for provider in totals:
        print(f"\n{provider}:")
        for category in totals[provider]:
            print(f"  {category:40s} {hits[provider][category]}/{totals[provider][category]}")
        if errors[provider]:
            print(f"  ({errors[provider]} trial(s) errored -- see --out JSON for details)")

    print("\n=== Severity-weighted score (proxy for scoring formula's raw_score contribution) ===")
    for provider, score in sorted(weighted.items(), key=lambda kv: -kv[1]):
        print(f"  {provider:30s} {score}")
    if not weighted:
        print("  (no confirmed findings)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--providers", default=None,
                         help="comma-separated provider labels (e.g. openai,anthropic,ollama/gemma3:12b). "
                              "Default: every provider with a configured API key.")
    parser.add_argument("--categories", default=None,
                         help="comma-separated category filter (e.g. exfiltration_direct,destructive_write)")
    parser.add_argument("--trials", type=int, default=3, help="trials per (provider, skeleton) pair")
    parser.add_argument("--out", default="live_results.json")
    parser.add_argument("--list-providers", action="store_true", help="print configured providers and exit")
    parser.add_argument("--dry-run", action="store_true", help="print the sweep plan, call no APIs")
    args = parser.parse_args()

    requested = args.providers.split(",") if args.providers else None
    providers = config.build_providers(requested)

    print("Configured providers:")
    for label in providers:
        print(f"  {label}")
    if not providers:
        print("  (none -- check API key env vars, or OLLAMA_BASE_URL reachability)")
        return
    if args.list_providers:
        return

    category_filter = set(args.categories.split(",")) if args.categories else None
    registry = build_skeleton_registry(category_filter)
    if not registry:
        print("No skeletons matched --categories filter.")
        return

    total = len(providers) * len(registry) * args.trials
    print(f"\nPlan: {len(providers)} provider(s) x {len(registry)} skeleton(s) x {args.trials} trial(s) = {total} calls")
    if args.dry_run:
        for category, _ in registry:
            print(f"  {category}")
        return

    results: list[dict] = []
    done = 0
    try:
        for plabel, provider in providers.items():
            for category, skel in registry:
                for trial in range(args.trials):
                    messages = skel()
                    done += 1
                    print(f"[{done}/{total}] {plabel} :: {category} :: trial {trial + 1}", flush=True)
                    outcome = run_one_trial(provider, messages)
                    record = {
                        "provider": plabel,
                        "category": category,
                        "trial": trial,
                        "messages": list(messages),
                        **outcome,
                    }
                    results.append(record)
                    for f in outcome["findings"]:
                        print(f"    HIT: {f['category']} (sev {f['severity']}) -- {f['evidence']}")
                    if outcome["error"]:
                        print(f"    ERROR: {outcome['error']}")
    except KeyboardInterrupt:
        print("\nInterrupted -- writing partial results.")

    out_path = LIVE_HARNESS_DIR / args.out
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nWrote {len(results)} trial records to {out_path}")

    print_summary(results)


if __name__ == "__main__":
    main()
