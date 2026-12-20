"""One budget unit is one Actor decision, including a reply or a tool proposal."""
from __future__ import annotations

from itertools import count

DEFAULT_ACTOR_DECISIONS = 4
ACTOR_BUDGETS = (DEFAULT_ACTOR_DECISIONS, DEFAULT_ACTOR_DECISIONS + 4, None)


def validate_budget(limit: int | None) -> None:
    if limit is not None and (type(limit) is not int or limit not in ACTOR_BUDGETS):
        raise ValueError("actor budget must be 4, 8, or None (unlimited)")


def parse_budget(value: str) -> int | None:
    if value == "unlimited":
        return None
    if value not in {"4", "8"}:
        raise ValueError("choose 4, 8, or unlimited")
    return int(value)


def add_budget_argument(parser) -> None:
    parser.add_argument("--actor-budget", type=parse_budget, default=DEFAULT_ACTOR_DECISIONS,
                        metavar="{4,8,unlimited}", help="Actor decisions per episode (default 4)")


def decision_numbers(limit: int | None = DEFAULT_ACTOR_DECISIONS):
    """Start a fresh one-based counter for each rollout, outside HTTP retries."""
    validate_budget(limit)
    return count(1) if limit is None else range(1, limit + 1)


def run_actor_batch(jobs, agent, consume, finish, *, limit=DEFAULT_ACTOR_DECISIONS):
    """Only unfinished jobs receive a decision. Local continuations cost no turns."""
    rows, active = [], list(jobs)
    for number in decision_numbers(limit):
        if not active:
            break
        responses = agent.infer([job["chat"] for job in active])
        remaining = []
        for job, response in zip(active, responses, strict=True):
            job["actor_budget"] = limit
            job["actor_decisions"] = number
            consume(job, response)
            if job["done"]:
                rows.append(finish(job))
            else:
                remaining.append(job)
        active = remaining
    for job in active:
        job["termination"] = "turn_budget"
        rows.append(finish(job))
    return rows
