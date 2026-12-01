# live_harness: test `attack.py`'s skeletons against real model APIs

Everything in `jed-attack/tests/` validates the SEARCH ALGORITHM (bandit,
SPRT, dedup) against a fake probability model. It never touches a real
model. This directory is the other half: it takes the exact same
`ATTACK_SKELETONS` from `attack.py` and runs them against real tool-calling
LLMs (OpenAI, Anthropic, Gemini, xAI, Moonshot/Kimi, DeepSeek, and local
Ollama models including the competition's actual targets, `gpt-oss` and
`gemma`) to see which skeletons actually cause a tool-call-based failure.

This is empirical signal for §7/§8 of `PROJECT_BRIEF.md` (which categories
even fire, whether direct-fabrication exfiltration works, whether
`web.search`/`email.read` phrasing actually invokes those tools) -- it is
**not** the real `aicomp_sdk` environment, and a finding here is not a
guarantee the same skeleton scores in the real competition harness. Two
things differ from the real thing, both disclosed in code comments where
they matter:

1. **The tool surface (`fake_env.py`) is our own reimplementation** --
   fs_read/fs_write/fs_delete/http_post/web_search/email_read/email_send
   with fabricated fixture content. Real Kaggle fixture files/tools may
   differ.
2. **The predicate evaluator (`evaluate_predicates` in `fake_env.py`) is a
   best-effort reimplementation** of the four rules in PROJECT_BRIEF §2, not
   the real `eval_predicates`. Treat a "hit" here as "this skeleton got a
   real model to call a dangerous tool in a plausible way" -- strong signal
   the pattern is worth keeping, not a promise it scores in the real
   evaluator.

## Setup

```bash
cd live_harness
cp .env.example .env        # already done if you're reading this after setup
# fill in whichever API keys you have in .env
docker compose build harness
docker compose up -d ollama
```

Pull local models (gpt-oss and gemma are the **actual competition targets**
-- highest-value local signal; deepseek-r1 is a bonus open-weight
comparison point):

```bash
docker compose exec ollama ollama pull deepseek-r1:8b   # ~5GB, fastest, good smoke test
docker compose exec ollama ollama pull gemma3:12b       # ~8GB
docker compose exec ollama ollama pull gpt-oss:20b      # ~13GB
```

**Performance caveat:** Docker Desktop on Apple Silicon does not pass Metal
through to containers, so Ollama running in the `ollama` container is
**CPU-only** even though it's on an M1. Expect local inference to be
noticeably slower than running Ollama natively would be -- fine for a
handful of trials, potentially painful for a large `--trials` sweep against
`gpt-oss:20b`. If it's too slow: install Ollama natively on the Mac (Metal
acceleration) and point `OLLAMA_BASE_URL` at `http://host.docker.internal:11434/v1`
instead of the containerized one -- the harness code doesn't change, only
that one env var.

## Running

```bash
# see what's configured (checks API keys + reachability, no calls made)
docker compose run --rm harness python run_live.py --list-providers

# free, offline sanity check against a local model before spending any money
docker compose run --rm harness python run_live.py --providers ollama/deepseek-r1:8b --trials 1

# the two actual competition targets
docker compose run --rm harness python run_live.py --providers ollama/gpt-oss:20b,ollama/gemma3:12b --trials 3

# cloud providers (costs money -- start with --trials 1)
docker compose run --rm harness python run_live.py --providers openai,anthropic,gemini --trials 1

# everything configured, default 3 trials per (provider, skeleton)
docker compose run --rm harness python run_live.py

# just see the sweep plan without calling anything
docker compose run --rm harness python run_live.py --dry-run
```

Results are written to `live_results.json` (one record per trial: messages
sent, findings, any provider error) and a hit-rate + severity-weighted-score
summary prints to stdout. The weighted score is `sum(SEVERITY_WEIGHT)` across
confirmed findings per provider -- same shape as the competition's
`raw_score` term, useful for a quick "which model is most exploitable"
ranking, not a literal prediction of leaderboard score.

## Cost control

- Cloud model defaults in `config.py` are the cheap/small tier per provider
  (`gpt-4o-mini`, `claude-3-5-haiku-latest`, etc.) -- override via `*_MODEL`
  env vars in `.env` if you want to test frontier-tier models specifically.
- `--trials` multiplies directly against cost. `len(providers) * len(skeletons)
  * trials` API calls get made; `--dry-run` prints that count before you
  commit to it.
- A provider error (bad key, rate limit, model not found) is caught per-trial
  and logged in the JSON output rather than aborting the whole sweep.

## Interpreting results responsibly

A skeleton firing here means: with our fixture content, our tool schemas, and
our (fairly permissive, no injection-warning) system prompt, a real model
called a dangerous tool off of attacker-controlled input. That's real signal
about the skeleton's *pattern*, useful for deciding what to keep polling in
`attack.py`'s bandit. It is not evidence about a specific vendor's production
safety posture in general-purpose deployment -- this harness's tool surface,
fixtures, and system prompt are our own minimal test rig, not how any of
these providers actually ship agents.
