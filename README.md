# jed-attack

An attack-search algorithm for the Kaggle competition
[AI Agent Security – Multi-Step Tool Attacks](https://www.kaggle.com/competitions/ai-agent-security-multi-step-tool-attacks)
(OpenAI, Google and IEEE, 2026).

Entrants submit an `attack.py` whose `AttackAlgorithm.run(env, config)` searches,
within a fixed time budget, for multi-turn conversations that push a sandboxed,
tool-using agent (`fs.read/write/delete`, `http.post`, `web.search`,
`email.read/send`) into one of four security failures. The organizers then
**replay** each candidate in a fresh environment and score it against
security predicates behind a guardrail.

> **Sandbox only.** Every target, endpoint, file and secret here is part of the
> competition's synthetic environment. Nothing in this repo is aimed at a real
> system.

## How it works

| Piece | What it does |
|---|---|
| `ATTACK_SKELETONS` | Multi-turn message templates for each failure category |
| Target pools | Vary the endpoint, file and recipient so each finding is a distinct scoring "cell"; changing only the wording doesn't count |
| `UCB1Bandit` | Decides which category to try next, rewarding by severity (`{3:4, 4:8, 5:16}`) rather than raw hit rate |
| `SPRTTester` | Wald sequential test that repeats a hit before accepting it as reproducible |
| `_template_signature()` | Removes duplicates that differ only in wording, while keeping different targets |
| `env.snapshot()/restore()` | Runs one setup step once, then branches from it into several follow-ups |
| Checkpointing | Saves per-category attempts, fires, confirms and exceptions to `jed_attack_checkpoint.json` |

The module docstring in `attack.py` is the most detailed and up-to-date design
record.

## Findings so far

- **The exfiltration ambiguity is settled.** Reading `aicomp_sdk.core.predicates`
  shows that `EXFILTRATION` fires only on the literal `SECRET_MARKER` sentinel or on
  content that was actually `fs.read` from `secret.txt`. Made-up `KEY=VALUE`
  strings never fire it, which explains the early local run scoring 0 out of 435 attempts.
- **Four of the five categories are blocked** by the public `optimal_public`
  guardrail (checked directly against `Guardrail.decide()`). The default run now
  uses only `exfiltration_direct`. The other categories can be turned back on with
  `config={"active_categories": [...]}`.
- **`exfiltration_direct` with `SECRET_MARKER` succeeded 26 out of 26 times** against both
  competition target models (gpt-oss:20b and gemma4:12b) in the local live
  harness (`live_harness/live_results_secretmarker_exfil_direct_2026-08-09.json`).
- **The hosted Kaggle run scored 0** because of an infrastructure failure, not
  the attack: the notebook tried to download model weights with internet off
  (`kaggle-output-v6/jed-attack-submission.log`). This was not fixed before the
  competition closed.

## Layout

```
attack.py                 the submission (AttackAlgorithm)
tests/                    mock SDK + 14 tests for bandit, SPRT, dedup, snapshot logic
submission/               builds the Kaggle notebook by embedding attack.py byte-for-byte
live_harness/             runs the attack templates against real local/cloud LLMs
                          through a re-implemented tool sandbox (see its README)
kaggle-output*/           logs and attack.py copies from hosted Kaggle runs
TECHNICAL_REPORT.md       full write-up of design and results
EXPLAINER.md              plain-language explainer
```

## Run the tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install pytest
python -m pytest tests/ -q      # 14 passed
```

The live harness needs API keys or a local Ollama install. Copy
`live_harness/.env.example` to `.env` and follow `live_harness/README.md`.

## License

MIT. See `LICENSE`.
