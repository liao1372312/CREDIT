"""Matched ToolSandbox Actor comparisons on already frozen Table 12 policies.

Supply one registered task scenario and its eight bank/retrieval decisions.
No bank selection, embedding requests or model fitting occur between arms.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from .actor_budget import decision_numbers
from .paper_7944_preflight import TOOL_SANDBOX_FULL_SHA, _git_head
from .paper_7944_protocol import PAPER_7944
from .v3.types import Context, Memory

METHODS = ("Relevance", "CMP", "Direct", "CREDIT")
RETRIEVERS = ("lexical-role", "frozen-dense")
ACTORS = (PAPER_7944.actor_model, PAPER_7944.secondary_actor_model)


@dataclass(frozen=True)
class FrozenPolicy:
    """One method/retriever's retained bank and ordered exposure for this task."""

    bank: tuple[Memory, ...]
    exposure: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "bank", tuple(self.bank))
        object.__setattr__(self, "exposure", tuple(self.exposure))
        ids = {m.uid for m in self.bank}
        if (len(ids) != len(self.bank) or any(not m.tokens for m in self.bank)
                or sum(m.cost for m in self.bank) > PAPER_7944.capacity_tokens):
            raise ValueError("invalid frozen memory bank")
        if (len(self.exposure) > PAPER_7944.max_exposed_records
                or len(set(self.exposure)) != len(self.exposure)
                or not set(self.exposure) <= ids):
            raise ValueError("exposure must select up to two distinct retained memories")

    def texts(self):
        lookup = {m.uid: m.content for m in self.bank}
        return tuple(lookup[uid] for uid in self.exposure)


class _BudgetReached(Exception):
    """Stop before requesting another decision, after the last action has executed."""


def _toolsandbox():
    root = Path(__file__).resolve().parents[1] / "vendor"
    source = root / "ToolSandbox-paper" / f"ToolSandbox-{TOOL_SANDBOX_FULL_SHA}"
    if not (source / "tool_sandbox").is_dir():
        source = root / "ToolSandbox"
        if _git_head(source) != TOOL_SANDBOX_FULL_SHA:
            raise RuntimeError("pinned ToolSandbox 165848b is required")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from tool_sandbox.common import execution_context as ec
    if not Path(ec.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError("a different ToolSandbox version is already loaded")
    from tool_sandbox.roles.execution_environment import ExecutionEnvironment
    from tool_sandbox.roles.openai_api_agent import OpenAIAPIAgent
    from tool_sandbox.roles.openai_api_user import OpenAIAPIUser
    return SimpleNamespace(ec=ec, agent=OpenAIAPIAgent, user=OpenAIAPIUser,
                           environment=ExecutionEnvironment)


def _state_hash(scenario):
    state = scenario.starting_context.to_dict(serialize_console=False)
    return sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()


def _complete(client, **kwargs):
    reply = client.chat.completions.create(**kwargs)
    # The upstream role uses the ID as a variable name in the tool console.
    for call in reply.choices[0].message.tool_calls or ():
        if not call.id.isidentifier() or not isinstance(json.loads(call.function.arguments), dict):
            raise ValueError("invalid ToolSandbox tool call")
    return reply


def run_toolsandbox_episode(context: Context, scenario, policy: FrozenPolicy, *,
                            client, simulator_seed: int, actor_model=PAPER_7944.actor_model,
                            actor_budget=PAPER_7944.max_actor_decisions) -> dict:
    """Use the benchmark's native dialogue, tool execution, and milestone evaluator."""
    turns = iter(decision_numbers(actor_budget))
    if actor_model not in ACTORS or not context.task_id or type(simulator_seed) is not int:
        raise ValueError("registered Actor, task ID and simulator seed required")
    initial_hash = _state_hash(scenario)
    upstream = _toolsandbox()
    ec = upstream.ec
    roles = ec.RoleType
    memories = policy.texts()

    class Actor(upstream.agent):
        def __init__(self):
            self.decisions = 0

        def model_inference(self, openai_messages, openai_tools):
            number = next(turns, None)
            if number is None:
                raise _BudgetReached
            messages = list(openai_messages)
            if memories:
                messages.insert(0, {"role": "system", "content":
                                "Advisory historical experience. Do not copy historical values.\n"
                                + json.dumps(memories, ensure_ascii=False)})
            response = _complete(client, model=actor_model, messages=messages, tools=openai_tools,
                                 temperature=PAPER_7944.actor_temperature, seed=context.seed)
            self.decisions = number
            return response

    class Simulator(upstream.user):
        def __init__(self):
            self.seed = simulator_seed

        def model_inference(self, openai_messages, openai_tools):
            return _complete(client, model=PAPER_7944.simulator_model, messages=openai_messages,
                             tools=openai_tools, temperature=PAPER_7944.simulator_temperature,
                             top_p=1.0, seed=self.seed)

    actor = Actor()
    # Scenario.play deep-copies starting_context. Restore the upstream global even on errors.
    with ec.new_context(scenario.starting_context):
        try:
            final = scenario.play(roles={roles.AGENT: actor, roles.USER: Simulator(),
                                         roles.EXECUTION_ENVIRONMENT: upstream.environment()},
                                  scenario_name=context.task_id)
            termination = "environment"
        except _BudgetReached:
            final = ec.get_current_context()
            termination = "turn_budget"
        result = scenario.evaluation.evaluate(execution_context=final,
                                              max_turn_count=scenario.max_messages)
    return {"task_id": context.task_id, "context_id": context.uid, "actor_model": actor_model,
            "actor_seed": context.seed, "simulator_seed": simulator_seed,
            "simulator_model": PAPER_7944.simulator_model, "initial_state_sha256": initial_hash,
            "bank": tuple(m.uid for m in policy.bank), "exposure": policy.exposure,
            "actor_budget": actor_budget, "actor_decisions": actor.decisions,
            "environment_message_limit": scenario.max_messages, "termination": termination,
            "success": bool(result.similarity >= 1 - 1e-8 and result.minefield_similarity == 0)}


def run_table12_budget_comparison(context: Context, scenario, *,
                                  policies: Mapping[tuple[str, str], FrozenPolicy],
                                  simulator_seed: int, client) -> list[dict]:
    """Compare two Actors and three budgets per frozen (method, retriever) pair."""
    keys = tuple(product(METHODS, RETRIEVERS))
    if set(policies) != set(keys):
        raise ValueError("all four methods and both retrievers are required")
    frozen = {key: policies[key] for key in keys}
    if any(not isinstance(policy, FrozenPolicy) for policy in frozen.values()):
        raise TypeError("provide frozen policies before any Actor calls")
    initial_hash = _state_hash(scenario)
    rows = []
    for (method, retriever), policy in frozen.items():
        for model, limit in product(ACTORS, PAPER_7944.actor_budget_comparison):
            row = run_toolsandbox_episode(context, scenario, policy, client=client,
                                          simulator_seed=simulator_seed, actor_model=model,
                                          actor_budget=limit)
            if row["initial_state_sha256"] != initial_hash or _state_hash(scenario) != initial_hash:
                raise ValueError("ToolSandbox starting state changed between paired arms")
            rows.append(dict(row, method=method, retriever=retriever))
    return rows
