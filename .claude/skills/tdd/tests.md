# Good and Bad Tests

## Good Tests

**Integration-style**: Test through real interfaces, not mocks of internal parts.

```python
# GOOD: tests observable behavior through the public interface
def test_mutually_preferred_pair_trades_at_rubinstein_cutoff():
    market = market_w()  # Talamàs (2019), Example 1.1
    solution = TalamasSolver(market, delta=0.98).solve()
    assert solution.rho["b1"] == pytest.approx(52.43, abs=0.005)
```

Characteristics:

- Tests behavior callers care about
- Uses the public interface only
- Survives internal refactors
- Describes WHAT, not HOW
- One logical assertion per test

## Bad Tests

**Implementation-detail tests**: Coupled to internal structure.

```python
# BAD: tests how the solver iterates, not what it computes
def test_solver_calls_value_iteration(mocker):
    spy = mocker.spy(_cutoffs, "value_iteration")
    TalamasSolver(market_w(), delta=0.98).solve(method="value_iteration")
    assert spy.call_count == 1
```

Red flags:

- Mocking internal collaborators
- Testing private functions
- Asserting on call counts/order
- Test breaks when refactoring without behavior change
- Test name describes HOW not WHAT
- Verifying through external means instead of the interface

```python
# BAD: bypasses the interface to verify
def test_experiment_writes_parquet(tmp_path):
    run_experiment(config, out=tmp_path)
    assert (tmp_path / "runs.parquet").exists()

# GOOD: verifies through the interface
def test_experiment_results_are_reloadable(tmp_path):
    results = run_experiment(config, out=tmp_path)
    assert load_results(tmp_path) == results
```

**Tautological tests**: Expected value restates the implementation, so the test passes by construction.

```python
# BAD: the expected value is recomputed the way the code computes it
def test_pair_cutoff():
    alpha = delta / (delta + (1 - delta) * n)
    expected = (v + alpha * c) / (1 + alpha)
    assert pair_cutoff(v, c, delta, n) == expected

# GOOD: the expected value comes from an independent source (the paper's Figure 3)
def test_pair_cutoff_matches_talamas_figure_3():
    assert pair_cutoff(v=100, c=0, delta=0.98, n=5) == pytest.approx(52.43, abs=0.005)
```

Independent sources for numerical expectations (literals from papers, hand-worked examples, a second method) are listed in the `scientific-code` skill.
