# Contributing to HERALD

## Development environment

```bash
git clone https://github.com/arnavkamath/herald.git && cd herald
make install          # editable install with dev + eval extras, installs pre-commit hooks
cp .env.example .env   # fill in API keys for anything that touches EDGAR/LLM/OpenAI
```

Quality gates (also enforced in CI):

```bash
make lint             # ruff check + ruff format --check + mypy
make test             # pytest
make test-cov         # pytest with the 75% coverage gate
```

Every module ships with type hints, Google-style docstrings, and a test file.
`ruff`, `ruff format`, and `mypy --strict` must pass before you commit; the
pre-commit hooks run them automatically.

## How to add a new agent

1. Create `herald/agents/<name>.py` with a class subclassing
   `herald.agents.base.Agent`. Implement `async def run(self, state: HeraldState)
   -> dict[str, Any]` returning only the state keys the agent owns.
2. Add a member to `AgentType` in `herald/agents/base.py`.
3. Register a builder in `herald/agents/factory.py` (inject dependencies through
   the factory's constructor — never import globals).
4. Wire the node and its edges in `herald/graph.py`. If it sits on a parallel
   fan-in, keep branch depths equal (see ARCHITECTURE.md → fan-in barrier).
5. Add `tests/unit/test_<name>.py` exercising the real logic against fakes from
   `tests/fakes.py`.

## How to add a new XBRL concept alias

Edit `herald/retrieval/xbrl_concepts.py`:

* For a **direct metric**, add or extend an entry in `CONCEPT_ALIASES`, ordering
  the candidate us-gaap concepts most-specific first.
* For a **ratio**, add a `DerivedMetric` to `DERIVED_METRICS` referencing its
  numerator/denominator metrics (and an optional subtraction fallback).
* Add a case to `tests/unit/test_xbrl_concepts.py` with a companyfacts fixture.

## Running the benchmark

```bash
make benchmark                    # all tiers via the CLI
# or, programmatically:
python -m herald.cli benchmark --tiers all
```

Tier 1 is scored automatically against XBRL. Tier 2/3 require the optional
`ragas` extra and live LLM access. Do **not** commit fabricated benchmark
results — the tables in the README are labelled targets until a real corpus run
fills them in.

## Commit messages

Conventional Commits, one logical change per commit:

```
feat(financial-agent): add XBRL concept alias fallback for revenue variants
fix(retrieval): correct RRF rank offset in reciprocal rank fusion
refactor(retrieval): extract cross-encoder re-ranking into standalone module
test(verifier): assert detection rate on injected numerical errors
docs: document the verification loop conditional edge
chore: pin dependencies to the tested stack
```

Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`.

## Pull request checklist

- [ ] `make lint` passes (ruff, format, mypy strict)
- [ ] `make test-cov` passes (coverage ≥ 75%)
- [ ] New/changed behaviour has meaningful assertions (not just smoke tests)
- [ ] Public functions and classes have type hints and Google-style docstrings
- [ ] No hardcoded model names, URLs, thresholds, or secrets — all via `Settings`
- [ ] Commits follow Conventional Commits and are atomic
- [ ] Docs/ADRs updated if an architectural decision changed
