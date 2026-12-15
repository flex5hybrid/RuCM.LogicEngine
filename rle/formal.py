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


class Argument(BaseModel, extra="forbid"):
    """Explicit propositional premises and conclusion, both in CNF."""

    premises: list[Clause] = Field(max_length=64)
    conclusion: list[Clause] = Field(min_length=1, max_length=64)


class InferenceResult(BaseModel):
    status: Literal["valid", "invalid", "inconsistent_premises", "unknown"]
    countermodel: dict[str, bool] = Field(default_factory=dict)


def infer(argument: Argument) -> InferenceResult:
    """Check whether satisfiable premises entail a conclusion.

    A countermodel is a complete Boolean assignment witnessing P and not C.
    Inconsistent premises are reported separately instead of vacuous validity.
    This is a proof about supplied formulas, never about natural-language text.
    """
    ctx = z3.Context()
    names = sorted({
        token.lstrip("!")
        for clause in argument.premises + argument.conclusion
        for token in clause
    })
    atoms = {name: z3.Bool(name, ctx) for name in names}

    def disjunction(clause):
        return z3.Or(*[
            z3.Not(atoms[token[1:]]) if token.startswith("!") else atoms[token]
            for token in clause
        ])

    solver = z3.Solver(ctx=ctx)
    solver.set(timeout=250)
    solver.add(*(disjunction(clause) for clause in argument.premises))
    status = solver.check()
    if status == z3.unsat:
        return InferenceResult(status="inconsistent_premises")
    if status != z3.sat:
        return InferenceResult(status="unknown")
    solver.add(z3.Not(z3.And(*(disjunction(c) for c in argument.conclusion))))
    status = solver.check()
    if status == z3.unsat:
        return InferenceResult(status="valid")
    if status != z3.sat:
        return InferenceResult(status="unknown")
    model = solver.model()
    return InferenceResult(
        status="invalid",
        countermodel={
            name: z3.is_true(model.eval(atom, model_completion=True))
            for name, atom in atoms.items()
        },
    )
