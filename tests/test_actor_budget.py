"""Offline unit tests only. No real benchmark, endpoint, or dataset is used."""
from argparse import ArgumentParser
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from credit import paper_7944_actor_budget as table
from credit import tau_credit_runner as tau
from credit.actor_budget import (
    ACTOR_BUDGETS,
    add_budget_argument,
    decision_numbers,
    run_actor_batch,
)
from credit.paper_7944_protocol import PAPER_7944
from credit.paper_7944_runner import _RegisteredExecutor
from credit.paper_7944_runtime import PhysicalRequest, PhysicalRequestLedger
from credit.v3.types import Context, Memory, Node, Role, SideEffect


class DecisionBudgetTests(TestCase):
    def test_defaults_and_cli(self):
        parser = ArgumentParser()
        add_budget_argument(parser)
        self.assertEqual(parser.parse_args([]).actor_budget, 4)
        self.assertEqual(PAPER_7944.max_actor_decisions, 4)
        self.assertEqual(ACTOR_BUDGETS, (4, 8, None))
        for name, limit in zip(("4", "8", "unlimited"), ACTOR_BUDGETS, strict=True):
            self.assertEqual(parser.parse_args(["--actor-budget", name]).actor_budget, limit)
        for invalid in (0, 5, -1, 4.0, True, "unlimited"):
            with self.assertRaises(ValueError):
                decision_numbers(invalid)

    def test_batch_has_individual_counters_and_final_action_is_consumed(self):
        def consume(job, record):
            job["tools"] += record
            if job["actor_decisions"] == job["end"]:
                job.update(done=True, termination="answer")

        for limit in ACTOR_BUDGETS:
            agent = Mock()
            agent.infer.side_effect = lambda chats: [3] * len(chats)
            jobs = [{"chat": [], "end": end, "tools": 0, "done": False} for end in (1, 4, 33)]
            rows = run_actor_batch(jobs, agent, consume, lambda job: job, limit=limit)
            last = limit if limit is not None else 33
            self.assertEqual([r["actor_decisions"] for r in rows], [1, 4, last])
            self.assertEqual(rows[1]["termination"], "answer")
            self.assertEqual(rows[2]["termination"], "answer" if limit is None else "turn_budget")
            self.assertEqual(rows[2]["tools"], 3 * last)
            self.assertEqual(agent.infer.call_count, last)

    def test_tau_counts_replies_and_tools_but_not_http_retries(self):
        for limit, expected in ((4, 4), (8, 8), (None, 35)):
            info = NS(model_dump=dict)
            env = Mock(wiki="wiki", task=NS(instruction="test"), tools_info=[])
            env.reset.return_value = NS(observation="hello", info=info)
            env.get_data_hash.return_value = "frozen"
            env.step.side_effect = [NS(info=info, observation="ok", reward=0, done=i == 35)
                                    for i in range(1, 36)]
            records = []

            def complete(messages, tools, records=records):
                records.append({"provider_model": "mock", "request_sha256": "a",
                                "response_sha256": "b", "network_attempts": 3})
                if len(records) % 2:
                    return {"message": {"tool_calls": [{"function": {"name": "tool"}}]}}
                return {"message": {"content": "ask user"}}

            clients = [NS(records=records, complete=complete), NS(records=[])]
            imports = (Mock(return_value=env), NS, "respond", None, {})
            with (patch.object(tau, "install_tau_imports", return_value=imports),
                  patch.object(tau, "make_chat", side_effect=clients),
                  patch.object(tau.random, "seed")):
                kwargs = {} if limit == 4 else {"actor_budget": limit}
                row = tau.run_episode("retail", 1, 7, [], env_path=None, **kwargs)
            self.assertEqual(row["actor_decisions"], expected)
            self.assertEqual(row["actor_budget"], limit)
            self.assertEqual(row["termination"], "environment" if limit is None else "turn_budget")
            self.assertEqual(row["simulator_seed"], 8)
            self.assertEqual(row["initial_state_sha256"], "frozen")
            self.assertEqual(row["http_attempts"], 3 * expected)
            self.assertEqual(row["tool_calls"], (expected + 1) // 2)
            self.assertEqual(env.step.call_count, expected)

    def test_registered_adapter_must_respect_budget(self):
        ledger = PhysicalRequestLedger()
        ids = []
        for i, status in enumerate(["failed", "ok", "ok", "ok", "ok", "ok"]):
            ids.append(str(i))
            ledger.charge(PhysicalRequest(str(i), "test", "pair", "candidate", "actor", status,
                                          model=PAPER_7944.actor_model, temperature=0.0))
        adapter = Mock()
        executor = _RegisteredExecutor(adapter, ledger)
        adapter.run.return_value = NS(request_ids=tuple(ids[:-1]))
        executor.run("context", ())
        adapter.run.assert_called_once_with("context", (), slots=None, actor_budget=4)
        adapter.run.return_value = NS(request_ids=tuple(ids))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            executor.run("context", ())


class FrozenComparisonTests(TestCase):
    def test_same_inputs_both_actors_and_all_three_limits(self):
        role = Role(("a",), ("b",), SideEffect.RO, "read")
        context = Context("id", "guard", (Node("n", role, "v"),), (), 77, task_id="task")
        memory = Memory("m", "note", (1,), None, "test")
        keys = list(product(table.METHODS, table.RETRIEVERS))
        policies = {key: table.FrozenPolicy((memory,), ("m",)) for key in keys}
        ec = NS(RoleType=NS(AGENT="a", USER="u", EXECUTION_ENVIRONMENT="e"),
                new_context=lambda ctx: nullcontext(), get_current_context=lambda: "final")
        upstream = NS(ec=ec, agent=object, user=object, environment=object)
        calls = []

        def play(*, roles, scenario_name):
            self.assertEqual(scenario_name, "task")
            for _ in range(10):
                roles["a"].model_inference([], [])
                roles["u"].model_inference([], [])
            return "final"

        def create(**kwargs):
            calls.append(kwargs)
            return NS(choices=[NS(message=NS(tool_calls=None))])

        client = NS(chat=NS(completions=NS(create=create)))
        scenario = NS(starting_context=NS(to_dict=lambda **kw: {"frozen": 1}),
                      play=play, max_messages=30,
                      evaluation=NS(evaluate=lambda **kw: NS(similarity=1, minefield_similarity=0)))
        with patch.object(table, "_toolsandbox", return_value=upstream):
            rows = table.run_table12_budget_comparison(context, scenario, policies=policies,
                                                       simulator_seed=99, client=client)
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({row["initial_state_sha256"] for row in rows}), 1)
        self.assertEqual({(row["method"], row["retriever"], row["actor_model"],
                           row["actor_budget"]) for row in rows},
                         set(product(table.METHODS, table.RETRIEVERS, table.ACTORS, ACTOR_BUDGETS)))
        for row in rows:
            self.assertEqual(row["actor_decisions"], row["actor_budget"] or 10)
            self.assertEqual(row["exposure"], ("m",))
            self.assertEqual(row["bank"], ("m",))
        self.assertEqual(len(calls), 2 * (4 + 8 + 10) * 16)
        for actor, user in zip(calls[::2], calls[1::2], strict=True):
            self.assertIn(actor["model"], table.ACTORS)
            self.assertEqual(actor["seed"], 77)
            self.assertIn("note", actor["messages"][0]["content"])
            self.assertEqual(user["model"], PAPER_7944.simulator_model)
            self.assertEqual(user["seed"], 99)
            self.assertEqual(user["messages"], [])

    def test_incomplete_or_invalid_policies_fail_before_execution(self):
        with self.assertRaises(ValueError):
            table.FrozenPolicy((), ("missing",))
        with self.assertRaises(ValueError):
            table.run_table12_budget_comparison(None, None, policies={}, simulator_seed=1,
                                                client=None)
