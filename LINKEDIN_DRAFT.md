# LinkedIn draft (copy/paste)

Tone: technical, honest, competition-focused. Do **not** claim leaderboard rank, “production-ready red teaming,” or that soft-harness hit rates equal Kaggle scores.

---

## Option A — short (recommended)

Building an attack-search system for the Kaggle competition **AI Agent Security – Multi-Step Tool Attacks** (OpenAI / Google / IEEE).

Instead of a fixed prompt list, the submission runs a severity-weighted UCB1 bandit over failure classes (exfiltration, untrusted→action, destructive write, confused deputy), confirms candidates with a sequential probability ratio test (SPRT) before trusting them, and deduplicates phrasing while preserving distinct tool-call targets (“cells”) that the scorer actually pays for.

What I validated so far:
• search logic under a mock environment (bandit + SPRT + dedup)
• attack skeletons against local tool-calling models (GPT-OSS / Gemma) in a soft harness
• packaging that embeds `attack.py` byte-for-byte into a Kaggle notebook

What I have *not* claimed yet: final public/private leaderboard score — that needs the real `aicomp_sdk` replay evaluator on Kaggle. Next step is the hosted run and reading the fire-rate telemetry.

If you work on agent security, guardrails, or evaluation harnesses: happy to compare notes.

#AISecurity #RedTeaming #LLMAgents #Kaggle #MachineLearning

---

## Option B — slightly longer (method focus)

Most agent “red teaming” demos are a handful of clever prompts. For the Kaggle multi-step tool-attack competition, that is the wrong unit of work.

I built **jed-attack**: an offline attack *search* loop that has to find multi-step tool failures a sandboxed agent will reproduce under independent replay.

Design choices that mattered:
1. **Severity-weighted bandit allocation** — a rare severity-5 exfil is worth chasing harder than a frequent severity-3 confused-deputy hit under the official convex weights.
2. **SPRT confirmation** — don’t flood the scorer with flukes; confirm reproducibility before recording a candidate.
3. **Cell-aware dedup** — collapse verb/framing paraphrases, keep distinct endpoints/files/recipients (they score as separate cells).
4. **Shared setup + snapshot/restore** — one untrusted-content probe, branch into multiple privileged actions without paying the setup cost each time.
5. **Ops for long budgets** — per-trial exception isolation, checkpointed telemetry, notebook packaging with AST round-trip checks.

Local soft-harness sweeps (not the official evaluator) showed both competition-target model families can execute the skeleton patterns; the real score still depends on Kaggle’s gym/replay path and private guardrail.

Submitting next. After the hosted run I’ll share what actually fired vs what only worked in the soft harness — that gap is the interesting part.

#AgentSecurity #RedTeam #LLMSafety #Kaggle #OpenSourceAI

---

## Do not post (accuracy traps)

- “Industrial / production-ready red teaming”
- Soft-harness percentages as if they were leaderboard ASR
- “Beat OptimalGuardrail” before the Kaggle score exists
- Vendor safety claims from the local FakeEnv (neutral system prompt + injected fixtures)
