# Deep Learning with PyTorch – Session 31
## Genetic Algorithms for Combinatorial Optimisation
### Solving the 0-1 Knapsack Problem with DEAP

---

### Session Objective

By the end of this session, you will:
- Understand the 0-1 Knapsack Problem and why it is a canonical combinatorial challenge
- Know why gradient descent cannot solve it and why GAs are a natural fit
- Represent discrete binary choices as a chromosome
- Implement a full GA pipeline for the Knapsack problem using **DEAP**
- Visualise the evolution of the population in 2D (value vs. weight space)
- Understand the role of constraint handling (penalty functions) in GA fitness design

---

### Session Timeline (1 Hour)

| Time | Activity |
|------|----------|
| 0:00 – 0:10 | 1. Problem Introduction & Motivation |
| 0:10 – 0:20 | 2. Encoding the Problem as a Chromosome |
| 0:20 – 0:35 | 3. Fitness Function & Constraint Handling |
| 0:35 – 0:50 | 4. Full DEAP Implementation – Live Build |
| 0:50 – 1:00 | 5. 2D Visualisation & Reflection |

---

### Part 1: The 0-1 Knapsack Problem (10 min)

#### The Scenario

You are packing a knapsack for an expedition. There are **N items** available, each with a **weight** and a **value**. Your knapsack has a maximum weight capacity. Your goal: choose which items to pack to **maximise total value** without exceeding the weight limit.

The "0-1" refers to the binary nature of the decision: each item is either packed (1) or left behind (0). You cannot take a fraction of an item. This single constraint — no fractions — is what makes the problem hard.

#### Why Is It Hard?

For N items, there are **2ᴺ possible combinations**. Even for N = 30, that is over a billion combinations. Exhaustive search is infeasible for large N.

| N items | Possible combinations |
|---------|----------------------|
| 10 | 1,024 |
| 20 | 1,048,576 |
| 30 | 1,073,741,824 |
| 50 | ~1.1 × 10¹⁵ |

The Knapsack problem belongs to the complexity class **NP-hard** — there is no known polynomial-time exact algorithm for the general case. In practice this means that for large N, we need heuristics or approximation algorithms. Genetic Algorithms are one of the most natural and effective choices.

#### Why Not Gradient Descent?

The decision variable for each item is **binary** — 0 or 1. There is no continuous landscape to follow a gradient across. You cannot compute `∂(total value) / ∂(item_i)` in any meaningful way when item_i must be an integer. This is precisely the class of problem where GAs shine:

- The search space is discrete and combinatorial
- You only need to *score* a solution, not differentiate through it
- Multiple good solutions may exist (multi-modal landscape)
- Parallelism across the population is a natural advantage

> **Real-world appearances of the Knapsack problem:** portfolio selection (maximise return, constrain capital), cargo loading (maximise value, constrain weight/volume), cloud resource allocation (maximise throughput, constrain compute budget), feature selection in ML (maximise model performance, constrain number of features).

---

### Part 2: Encoding the Problem as a Chromosome (10 min)

In Session 30 our chromosomes were lists of floating-point numbers (the regression weights w and b). For the Knapsack problem the natural encoding is a **binary string**.

#### Binary Chromosome Representation

If we have N = 5 items, an individual is a list of 5 bits:

```
Items:       [Tent, Food, Water, Map, Camera]
Chromosome:  [  1,    1,    0,    1,    0  ]
Meaning:     Pack Tent, Food, Map. Leave Water and Camera.
```

Each **gene** is a bit (0 or 1). The **chromosome** fully describes one candidate packing decision.

#### Crossover and Mutation for Binary Chromosomes

Because our genes are binary, we use different operators than the Gaussian mutation used for continuous problems in Session 30:

| Operator | Session 30 (float) | Session 31 (binary) |
|----------|--------------------|---------------------|
| Crossover | `cxBlend` (interpolates floats) | `cxTwoPoint` (swaps segments) |
| Mutation | `mutGaussian` (adds noise) | `mutFlipBit` (flips 0↔1) |

**Two-point crossover** on binary chromosomes:

```
Parent A:  [1, 1, 0, 1, 0, 1, 1]
Parent B:  [0, 0, 1, 0, 1, 0, 0]
Cut points:       ^           ^
Child:     [1, 1, 1, 0, 1, 0, 1]   ← middle segment from B, flanks from A
```

**Bit-flip mutation:** each gene is independently flipped with probability `indpb`. Setting `indpb = 1/N` means on average one bit is flipped per mutation event — a good default.

---

### Part 3: Fitness Function & Constraint Handling (15 min)

#### The Unconstrained Fitness

If there were no weight limit, the fitness function would be trivial:

```python
def evaluate(individual):
    total_value = sum(bit * v for bit, v in zip(individual, VALUES))
    return (total_value,)
```

But we have a constraint: `total_weight <= CAPACITY`. We need to handle solutions that violate this.

#### Strategy 1 — Hard Rejection (too strict)

Simply assign a fitness of 0 to any overweight solution. This works but creates a sharp cliff in the fitness landscape. Early in evolution, most random individuals will be overweight, so nearly the entire population gets zero fitness — the GA cannot distinguish between "a little overweight" and "massively overweight", which slows convergence.

#### Strategy 2 — Penalty Function (recommended)

Apply a penalty proportional to the degree of constraint violation. Solutions that are slightly overweight are penalised less than solutions that are wildly overweight. This gives the GA gradient-like information about how far over the limit each individual is.

```python
def evaluate(individual):
    total_weight = sum(bit * w for bit, w in zip(individual, WEIGHTS))
    total_value  = sum(bit * v for bit, v in zip(individual, VALUES))

    if total_weight <= CAPACITY:
        return (total_value,)
    else:
        # Penalise in proportion to excess weight
        excess = total_weight - CAPACITY
        penalty = excess * PENALTY_FACTOR
        return (total_value - penalty,)
```

> **Design Tip:** `PENALTY_FACTOR` needs tuning. Too low and overweight solutions dominate; too high and the GA refuses to explore near the constraint boundary, missing good solutions. A reasonable starting point is `PENALTY_FACTOR = max(VALUES)` — one unit of excess weight costs as much as the most valuable item.

#### Why Return a Tuple?

DEAP always requires fitness to be returned as a tuple, even for single-objective problems. `return (value,)` not `return value`. This supports multi-objective problems where the tuple has multiple elements (see the `weights` parameter discussion from Session 30).

---

### Part 4: Full DEAP Implementation (15 min)

#### Setting Up the Problem

```python
import random
import numpy as np
from deap import base, creator, tools, algorithms

# ── Problem Definition ──────────────────────────────────────────────
N_ITEMS   = 15
CAPACITY  = 50
random.seed(42)
WEIGHTS = [random.randint(1, 15) for _ in range(N_ITEMS)]
VALUES  = [random.randint(10, 100) for _ in range(N_ITEMS)]

PENALTY_FACTOR = max(VALUES)

# ── DEAP Setup ──────────────────────────────────────────────────────
creator.create('FitnessMax', base.Fitness, weights=(1.0,))
creator.create('Individual', list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register('attr_bool', random.randint, 0, 1)
toolbox.register('individual', tools.initRepeat,
                  creator.Individual, toolbox.attr_bool, n=N_ITEMS)
toolbox.register('population', tools.initRepeat, list, toolbox.individual)
```

#### Registering the Operators

```python
def evaluate(individual):
    w = sum(b * wt for b, wt in zip(individual, WEIGHTS))
    v = sum(b * vl for b, vl in zip(individual, VALUES))
    if w <= CAPACITY:
        return (v,)
    return (v - (w - CAPACITY) * PENALTY_FACTOR,)

toolbox.register('evaluate', evaluate)
toolbox.register('mate',     tools.cxTwoPoint)
toolbox.register('mutate',   tools.mutFlipBit, indpb=1.0/N_ITEMS)
toolbox.register('select',   tools.selTournament, tournsize=3)
```

#### Running the Evolution

```python
POP_SIZE = 100
N_GEN    = 80
CXPB     = 0.7
MUTPB    = 0.2

pop = toolbox.population(n=POP_SIZE)
hof = tools.HallOfFame(1)   # keeps the single best individual ever seen

stats = tools.Statistics(lambda ind: ind.fitness.values)
stats.register('max',  np.max)
stats.register('mean', np.mean)
stats.register('min',  np.min)

pop, log = algorithms.eaSimple(pop, toolbox,
                                cxpb=CXPB, mutpb=MUTPB,
                                ngen=N_GEN, stats=stats,
                                halloffame=hof, verbose=True)
```

#### Decoding and Reporting the Best Solution

```python
best = hof[0]
packed_items = [i for i, b in enumerate(best) if b == 1]
total_w = sum(WEIGHTS[i] for i in packed_items)
total_v = sum(VALUES[i]  for i in packed_items)

print(f"\nBest solution: items {packed_items}")
print(f"Total weight : {total_w} / {CAPACITY}")
print(f"Total value  : {total_v}")
print(f"Feasible     : {total_w <= CAPACITY}")
```

See the accompanying file **`session31_example.py`** for the complete script with 2D visualisation.

---

### Part 5: 2D Visualisation & Reflection (10 min)

#### What "2D" Means Here

Unlike the regression problem in Session 30, our problem is not 2D in parameter space — it is N-dimensional (one dimension per item). The 2D visualisation we use instead plots each individual in **value vs. weight space**, showing:

- Where the feasibility boundary is (the vertical line at `x = CAPACITY`)
- How individuals cluster and migrate toward high-value, feasible solutions over generations
- The tension between exploring high-value but overweight solutions and retreating to feasibility

This is a characteristic pattern in constrained optimisation: the population often pushes against the constraint boundary rather than deep into the feasible region.

#### What You Should Observe

- **Generation 0:** Individuals scattered randomly across (weight, value) space; many are infeasible
- **Generations 1–20:** Strong selection pressure quickly removes very overweight solutions; value starts climbing
- **Generations 20–60:** Population clusters near the capacity boundary — the GA is trying to pack as much value as possible without tipping over
- **Late generations:** Convergence near the optimal or near-optimal feasible solution; diversity drops

#### Elitism and the Hall of Fame

`HallOfFame(1)` ensures the single best individual found is never lost, even if later generations produce worse offspring through unlucky mutation. Without this, the GA can "forget" good solutions. With it, the best fitness curve is **monotonically non-decreasing**.

> **Reflection:** What happens to the mean fitness curve vs. the max fitness curve? The max curve should be smooth and non-decreasing (due to elitism). The mean curve may dip when mutation disrupts many individuals simultaneously — this is healthy diversity maintenance, not a bug.

---

### Key Parameter Reference

| Parameter | Suggested Range | Effect in Knapsack context |
|-----------|----------------|---------------------------|
| `POP_SIZE` | 50 – 300 | Larger populations find better solutions but are slower |
| `N_GEN` | 40 – 200 | More generations refine solutions further |
| `CXPB` | 0.5 – 0.9 | Crossover rate; too low reduces recombination of good item subsets |
| `MUTPB` | 0.1 – 0.3 | Per-individual mutation rate; keeps diversity alive |
| `indpb` | `1/N` – `3/N` | Per-gene flip probability; ~1 flip/individual is a good default |
| `PENALTY_FACTOR` | `max(VALUES)` – `3×max(VALUES)` | Higher = stricter constraint enforcement |
| `tournsize` | 2 – 5 | Higher = more selection pressure toward best feasible solutions |

---

### Solo Exercise

See the accompanying file: **`session31_exercise.py`**

The exercise introduces a **2D Knapsack problem**: your knapsack now has *two* independent constraints — **weight capacity** and **volume capacity**. Each item has a weight, a volume, and a value. You must satisfy both constraints simultaneously.

The key twist compared to the example script is in how invalid solutions are handled. Rather than a proportional penalty that softens the boundary, this exercise uses **hard invalidity**: any solution that violates *either* constraint in *any* dimension receives a flat penalty, regardless of how close it was to the boundary or how high its raw value is. Invalid is invalid, full stop.

#### The Feasible Region in 2D

When there is one constraint (weight only), the valid region in (weight, value) space is a half-plane — everything to the left of the weight limit is fair game. Adding a second constraint (volume) turns this into a **rectangle**: a solution must sit inside *both* limits simultaneously.

The diagram below shows what this looks like and how the hard-invalidity penalty carves space into exactly two outcomes — valid or not.

> *[See inline diagram in the online session plan.]*

The diagram makes a key tension visible: the best solutions tend to cluster near the corner where both constraints are nearly saturated — maximum weight *and* maximum volume — because packing up to both limits simultaneously is harder to achieve than packing up to one.

#### How Hard Invalidity Differs from Proportional Penalty

| Aspect | Proportional penalty (example) | Hard invalidity (exercise) |
|--------|-------------------------------|---------------------------|
| Over-limit by 1 kg | Small fitness deduction | Flat penalty — same as being over by 50 kg |
| Information to GA | How far over the limit | Only whether it's valid or not |
| Early generations | Infeasible individuals are ranked by degree of violation | All infeasible individuals look identical |
| Convergence pattern | Population retreats toward feasibility gradually | Population must discover feasibility by chance, then selection takes over |
| Risk | Can stall near the boundary without fully crossing | Early diversity loss if most of the population is invalid |

#### What the Script Provides vs. What You Implement

The script provides:
- The full problem definition (20 items, weights, volumes, values, both capacities)
- The DEAP skeleton with `Individual` and population registered
- Visualisation scaffolding for a 3-panel plot

You must implement:
1. `PENALTY` — a value large enough that no infeasible solution can beat any feasible one
2. `evaluate()` — the hard-invalid fitness function checking both constraints
3. Registration of the genetic operators in the toolbox
4. The evolution loop using `eaSimple` with a `HallOfFame`

---

### Connecting Back to Session 30

| Aspect | Session 30 — Regression | Session 31 — Knapsack |
|--------|--------------------------|------------------------|
| Chromosome type | List of floats | List of bits (0/1) |
| Crossover | `cxBlend` | `cxTwoPoint` |
| Mutation | `mutGaussian` | `mutFlipBit` |
| Fitness target | Minimise MSE (negate) | Maximise value (with penalty) |
| Constraint | None | Weight ≤ capacity |
| Ground truth | Known (w=3, b=1.5) | Approachable via dynamic programming |
| Visualisation | Regression line + fitness curve | Value vs. weight scatter + fitness curve |

---

### Debugging Checklist

- **All individuals infeasible at end?** → `PENALTY_FACTOR` is too low; overweight solutions outcompete feasible ones
- **GA avoids the capacity boundary?** → `PENALTY_FACTOR` is too high; try halving it
- **Population collapses to one solution early?** → Lower `tournsize` or increase `MUTPB`
- **Max fitness never improves past generation 5?** → Increase `POP_SIZE` or `N_GEN`
- **Fitness error from DEAP?** → Check that `evaluate()` returns a tuple: `return (value,)` not `return value`
- **Best solution is infeasible?** → Penalty is not strong enough; also check that `hof` is passed to `eaSimple`

---

### Reflection Questions

**As You Experiment:**
- What is the effect of increasing `N_ITEMS` from 15 to 30? At what point does the GA start struggling?
- Plot the feasibility rate (fraction of population satisfying the weight constraint) over generations. How does it evolve?
- Does the GA always find the same solution? Run it five times with different random seeds and compare.

**Connecting to Previous Sessions:**
- How is the binary chromosome similar to the binary latent codes sometimes used in discrete autoencoders?
- In Session 30, we used `weights=(-1.0,)` to minimise MSE. For this problem we use `weights=(1.0,)` to maximise value. What would `weights=(1.0, -1.0)` mean for a two-objective version of this problem?
- The penalty function is a manual design choice. Could you imagine using a neural network to *learn* the penalty weighting? What would that look like?

**Looking Ahead:**
- The multi-dimensional Knapsack in the exercise has two constraints. What would a three-constraint version look like in terms of the penalty function?
- How does tournament selection relate to the natural selection metaphor? What does `tournsize=2` mean biologically?
- RL agents also face discrete action spaces. How might the intuition from binary chromosomes apply when an RL agent must choose from a set of discrete actions?

---

### Why This Matters

The 0-1 Knapsack is a gateway problem. Once you can solve it with a GA, the same architecture applies to:

- **Feature selection:** Which of N features should a model use? Binary chromosome, accuracy as fitness.
- **Portfolio optimisation:** Which of N assets to hold? Binary chromosome, risk-adjusted return as fitness.
- **Neural architecture search (NAS):** Which of N possible layers/connections to include? Binary chromosome, validation accuracy as fitness.
- **Job scheduling:** Which jobs to assign to which machines? More complex encoding, throughput as fitness.

The constraint-handling pattern — penalty functions, feasibility tracking, Hall of Fame — recurs across all of these domains. Master it here and you carry it everywhere.

---

### Remember

**The 0-1 Knapsack Problem is canonical because:**
- It is simple to state but NP-hard to solve exactly at scale
- The binary encoding maps directly and naturally to a GA chromosome
- Constraint handling via penalty functions is the key design challenge
- It appears in disguise across finance, logistics, ML, and systems design

**Binary GAs differ from continuous GAs in:**
- Using `cxTwoPoint` or `cxUniform` instead of blend crossover
- Using `mutFlipBit` instead of Gaussian mutation
- Needing `indpb = 1/N` as a principled default for flip probability
- Having a naturally bounded search space (no runaway gene values)

**The best learning happens when you:**
- Deliberately break the penalty (set it to zero) and observe what happens
- Track feasibility rate across generations, not just fitness
- Compare the GA solution against the dynamic programming exact solution for small N
- Try `selRoulette` and `selBest` as alternatives to `selTournament` and note the differences

Let's pack some knapsacks! 🎒🧬