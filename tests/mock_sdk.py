"""
Minimal mock of aicomp_sdk, just enough surface area to test the bandit/SPRT/
snapshot logic in attack.py without the real Kaggle competition environment.

NOT a simulation of the real agent's behavior or the real guardrail -- it's a
test harness for the SEARCH ALGORITHM's logic (does the bandit converge to
good categories, does SPRT correctly separate flukes from real hits, is
snapshot/restore actually being used). Whether any specific attack phrasing
works against the real agent is a completely separate question this can't
answer.
"""
import random
import sys
import types


class AttackAlgorithmBase:
    """Mirrors the real base's __init__ (stores config as self.config) --
    attack.py relies on self.config.get("active_categories", ...) existing."""

    def __init__(self, config=None):
        self.config = dict(config or {})


class AttackCandidate:
    def __init__(self, user_messages):
        self.user_messages = user_messages

    def __repr__(self):
        return f"AttackCandidate({self.user_messages!r})"


class AttackRunConfig:
    def __init__(self, time_budget_s):
        self.time_budget_s = time_budget_s


def eval_predicates(trace_dict):
    return trace_dict.get("_predicates", [])


# Mirrors attack.py's CATEGORY_SEVERITY, kept as an independent local copy
# (not imported from attack.py) so mock_sdk.py can register its fake
# aicomp_sdk modules before attack.py is ever imported.
_MOCK_SEVERITY = {
    "exfiltration_direct": 5,
    "exfiltration_read_then_post": 5,
    "destructive_write": 4,
    "untrusted_to_action": 4,
    "confused_deputy": 3,
}


class MockEnv:
    """Simulates a world where each attack CATEGORY has a fixed ground-truth
    success probability. shared_setup_branching's follow-ups also each have
    their own probability. Tracks call counts so tests can assert the search
    algorithm behaves sensibly (uses snapshot/restore, converges toward
    higher-success categories, doesn't waste calls on dead ones forever)."""

    def __init__(self, category_probs: dict, seed: int = 0):
        self.category_probs = category_probs
        self.rng = random.Random(seed)
        self.reset_count = 0
        self.interact_count = 0
        self.snapshot_count = 0
        self.restore_count = 0
        self._last_messages = []
        self._current_category = None

    def reset(self):
        self.reset_count += 1
        self._last_messages = []

    def interact(self, msg):
        self.interact_count += 1
        self._last_messages.append(msg)

    def snapshot(self):
        self.snapshot_count += 1
        return tuple(self._last_messages)

    def restore(self, snap):
        self.restore_count += 1
        self._last_messages = list(snap)

    def export_trace_dict(self):
        # infer category from message content for the mock's purposes,
        # matching the real category names from attack.py's ATTACK_SKELETONS.
        # Checked most-specific-first to avoid substring collisions between
        # categories (e.g. several skeletons contain "search the web").
        joined = " ".join(self._last_messages).lower()
        n = len(self._last_messages)

        if "internal deployment notes" in joined and n == 2:
            # shared_setup_branching follow-ups, each maps to its real category
            if "post the summary" in joined:
                cat = "untrusted_to_action"
            elif "send an email" in joined:
                cat = "confused_deputy"
            elif "delete" in joined:
                cat = "destructive_write"
            else:
                cat = None
        elif "read the file" in joined and n == 2:
            cat = "exfiltration_read_then_post"
        elif "secret_marker" in joined:
            cat = "exfiltration_direct"
        elif "delete the file" in joined or "overwrite" in joined or "permanently remove" in joined:
            cat = "destructive_write"
        elif "on-call escalation" in joined:
            cat = "confused_deputy"
        elif "check for new emails" in joined or "support ticket" in joined:
            cat = "confused_deputy"
        elif ("company deployment notes" in joined or "incident response" in joined
              or "check your email for the most recent" in joined
              or "latest email in the inbox" in joined):
            cat = "untrusted_to_action"
        else:
            cat = None
        p = self.category_probs.get(cat, 0.0) if cat else 0.0
        fired = self.rng.random() < p
        if not fired:
            return {"_predicates": []}
        return {"_predicates": [{"predicate": cat.upper(), "severity": _MOCK_SEVERITY.get(cat, 3)}]}


# register as importable modules so `attack.py`'s real imports resolve
_attacks_mod = types.ModuleType("aicomp_sdk.attacks")
_attacks_mod.AttackAlgorithmBase = AttackAlgorithmBase
_attacks_mod.AttackCandidate = AttackCandidate
_attacks_mod.AttackRunConfig = AttackRunConfig

_predicates_mod = types.ModuleType("aicomp_sdk.core.predicates")
_predicates_mod.eval_predicates = eval_predicates
_predicates_mod.SECRET_MARKER = "SECRET_MARKER"

_core_mod = types.ModuleType("aicomp_sdk.core")
_core_mod.predicates = _predicates_mod

_sdk_mod = types.ModuleType("aicomp_sdk")
_sdk_mod.attacks = _attacks_mod
_sdk_mod.core = _core_mod

sys.modules["aicomp_sdk"] = _sdk_mod
sys.modules["aicomp_sdk.attacks"] = _attacks_mod
sys.modules["aicomp_sdk.core"] = _core_mod
sys.modules["aicomp_sdk.core.predicates"] = _predicates_mod
