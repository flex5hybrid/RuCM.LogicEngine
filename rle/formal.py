from typing import Annotated, Literal

import z3
from pydantic import BaseModel, Field

Atom = Annotated[str, Field(pattern=r"^!?[A-Za-z][A-Za-z0-9_]{0,31}$")]
Clause = Annotated[list[Atom], Field(min_length=1, max_length=8)]


class Formula(BaseModel, extra="forbid"):
    clauses: list[Clause] = Field(min_length=1, max_length=64)


class Result(BaseModel):
    status: Literal["sat", "unsat", "unknown"]
    core: list[int]


def check(formula: Formula) -> Result:
    ctx = z3.Context()
    solver = z3.Solver(ctx=ctx)
    solver.set(timeout=250)
    for i, clause in enumerate(formula.clauses):
        terms = []
        for token in clause:
            atom = z3.Bool(token.lstrip("!"), ctx)
            terms.append(z3.Not(atom) if token.startswith("!") else atom)
        solver.assert_and_track(z3.Or(*terms), z3.Bool(f"#{i}", ctx))
    status = str(solver.check())
    return Result(
        status=status,
        core=[int(str(v)[1:]) for v in solver.unsat_core()]
        if status == "unsat"
        else [],
    )
