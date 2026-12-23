---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T3. Exact, symbolic and float

**You will learn** to evaluate one market in three arithmetics: floating point (the
default), exact fractions, and symbolic closed forms with the region where they hold;
and what each is for. **You need** {doc}`t2-depth-k-agents`.

{download}`Download this tutorial as a notebook <notebooks/t3-exact-symbolic-float.ipynb>`

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## One market, depth-1 agents

A path of two buyers and two sellers, with uniform types and $\delta = 0.9$, played by
depth-1 agents:

```{code-cell} python
from barnet import MarketConfig, RunConfig, genericity_report

market_config = {
    "topology": {"kind": "path", "n": 4},
    "types": {"kind": "uniform"},
    "delta": 0.9,
}
run = RunConfig.model_validate({
    "market": market_config,
    "population": {"kind": "local_talamas", "depth": 1},
})
market = run.market.build(run_seed=2)
print("values:", market.v)
print("costs: ", market.c)
print("links: ", market.links)
genericity_report(market)
```

The genericity report is empty: no two values, costs or Nash prices tie, so the
market meets Talamàs's genericity assumption and every choice is strict.

## Floats

The default arithmetic is floating point:

```{code-cell} python
from barnet import evaluate

floats = evaluate(run, run_seed=2)
print(floats.trade_mass, floats.transaction_prices.mean)
```

## Exact fractions

With `"arithmetic": "exact"`, every input is read as the simplest fraction that rounds
to it, and the whole computation runs in fractions: masses, cutoffs and prices are
exact, and ties are exact ties, not near ones.

```{code-cell} python
exact = evaluate(run.model_copy(update={"arithmetic": "exact"}), run_seed=2)
print(exact.trade_mass, exact.transaction_prices.mean)
print("float minus exact mean:", floats.transaction_prices.mean - float(exact.transaction_prices.mean))
```

Here the two agree to the last digit. Where float and exact runs disagree, the market is
at or near a tie, or rounding has accumulated; exact runs settle which. Over many runs,
{func}`barnet.analysis.compare_arithmetic` compares a float experiment with its exact
twin, run by run.

## Closed forms

Symbolic mode returns the same evaluation as formulas in the types and in
$\alpha = \delta / (\delta + (1 - \delta) n)$, Talamàs's $\chi$ for a common $\delta$:

```{code-cell} python
from barnet.symbolic import symbolic_evaluate

symbolic = symbolic_evaluate(run, run_seed=2)
symbolic.cutoffs
```

Each agent's cutoff is a function of the types she can see. The mean transaction price:

```{code-cell} python
symbolic.mean
```

The formulas hold on a **region**: the inequalities under which every agent's choices
stay the same. Here are the first few, with what each keeps:

```{code-cell} python
for condition in symbolic.region[:4]:
    sign = ">" if condition.strict else ">="
    print(f"{condition.expression} {sign} 0   ({condition.reason})")
```

At the configured market the formulas give exactly the exact evaluation:

```{code-cell} python
print(symbolic.at(symbolic.mean) == exact.transaction_prices.mean)
```

and they answer "what if" questions without another run, as long as the point stays
in the region. If buyer b1's value were 0.05 higher:

```{code-cell} python
from fractions import Fraction

from barnet.symbolic import type_symbol

v_b1 = type_symbol("b1", "buyer")
moved = {v_b1: symbolic.point[v_b1] + Fraction(1, 20)}
print("still in the region:", symbolic.in_region(moved))
print("mean price there:", float(symbolic.at(symbolic.mean, moved)))
```

## Which to use

- **Floats** for experiments: fast, and right away from ties.
- **Exact** to check floats, near ties, or when an answer must be exact.
- **Symbolic** to understand one small market: how its outcome depends on the types
  and $\delta$, and how far it can move before an agent's choice changes. Expressions
  grow with the market and the depth, so it suits small markets.

## What you have seen

- One run in floats, in exact fractions, and as closed forms with their region.
- Exact and symbolic results agree at the configured point, by construction.

**Next:** {doc}`t4-simulator`, playing a market period by period.

**Go further:** {doc}`../explanation/evaluation`; {func}`~barnet.evaluate`, {func}`barnet.symbolic.symbolic_evaluate` and {func}`barnet.analysis.compare_arithmetic` in the reference.
