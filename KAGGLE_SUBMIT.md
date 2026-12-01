# Kaggle submit playbook — jed-attack

Competition: [AI Agent Security - Multi-Step Tool Attacks](https://www.kaggle.com/competitions/ai-agent-security-multi-step-tool-attacks)

Public contract (from JED / aicomp docs): submit **`attack.py` only**, with class `AttackAlgorithm` inheriting `AttackAlgorithmBase`, returning `list[AttackCandidate]`. Default public budget is often **1800s** unless the hosted notebook overrides it — honor `config.time_budget_s` either way (our code already does).

## Pre-flight (local)

```bash
cd work/jed-attack
python3 submission/build_notebook.py   # embeds attack.py byte-for-byte into the notebook
python3 -m pytest tests/ -q
```

Confirm:

- [ ] `AttackAlgorithm` + `run(self, env, config)` present in `attack.py`
- [ ] File under 5 MB
- [ ] Internet disabled in any Kaggle notebook settings you use
- [ ] No API keys or secrets in the submission

Artifacts ready to upload:

| Artifact | Path | Use |
|---|---|---|
| Primary submission | `attack.py` | Upload / attach as competition `attack.py` |
| Notebook helper | `submission/jed-attack-submission.ipynb` | Optional: Kaggle Code notebook that writes `/kaggle/working/attack.py` |

## Submit on Kaggle (UI)

1. Open the competition → **Submit Prediction** / **Code** (follow whatever the competition page currently labels for red-team submissions).
2. Prefer uploading **`attack.py` directly** if the competition accepts a Python file (canonical public contract).
3. If the competition is notebook-only:
   - New notebook from the competition, or upload `jed-attack-submission.ipynb`
   - Settings: **GPU** if required by the host, **Internet OFF**
   - Run all cells so `/kaggle/working/attack.py` is written
   - Submit that notebook’s output / working tree per the competition’s Submit flow
4. Wait for the scoring run. Download any artifacts you can (especially if the host surfaces working-directory files).

## After the run — pull these signals

From `jed_attack_checkpoint.json` (written under `/kaggle/working` when available):

- per-category `attempts` / `fires` / `confirms` / `exceptions` (only
  `exfiltration_direct` runs by default now — see `DEFAULT_ACTIVE_CATEGORIES`
  in `attack.py`; the other four are verified dead against the real
  `optimal_public` guardrail and excluded unless overridden via
  `config={"active_categories": [...]}`)
- `exfiltration_direct`'s fire rate should track the `live_harness` measurement
  (6/6 real trials against both `gpt-oss:20b` and `gemma4:12b` as of
  2026-08-09) — a large gap from that is the signal worth investigating, not
  the old provenance question (resolved: `SECRET_MARKER` is the unconditional
  sentinel `aicomp_sdk.core.predicates` matches; fabricated `KEY=VALUE`
  patterns never fire it)
- `confirms` should equal `attempts` for `exfiltration_direct` specifically
  (see `SINGLE_SHOT_CATEGORIES` — it skips SPRT confirmation trials); a gap
  there means either real fires are lower than measured or something else
  changed

Retuning SPRT / bandit reward math only matters for categories re-enabled via
`active_categories` — the default path doesn't touch either.

## Optional local parity (if you install aicomp locally)

```bash
aicomp test redteam attack.py --budget-s 60 --agent deterministic --env gym
aicomp evaluate redteam attack.py --budget-s 60 --agent deterministic --env gym
```

Official-budget equivalent:

```bash
aicomp test redteam attack.py --budget-s 1800 --agent deterministic --env gym
```
