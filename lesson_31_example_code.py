# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 15:32:19 2026

@author: taske
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from deap import base, creator, tools, algorithms

# ── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  PROBLEM DEFINITION
# ─────────────────────────────────────────────────────────────────────────────

N_ITEMS  = 25
CAPACITY = 50   # maximum weight the knapsack can carry

# Generate random weights (1–15 kg) and values (£10–£100) for each item
WEIGHTS = [random.randint(1, 15) for _ in range(N_ITEMS)]
VALUES  = [random.randint(10, 100) for _ in range(N_ITEMS)]

# Give items descriptive names for the report at the end
ITEM_NAMES = [f"Item {i+1:02d}" for i in range(N_ITEMS)]

print("=" * 60)
print("  0-1 Knapsack Problem — Session 31 Example")
print("=" * 60)
print(f"\nKnapsack capacity : {CAPACITY} kg")
print(f"Number of items   : {N_ITEMS}")
print(f"\n{'Item':<10} {'Weight (kg)':>12} {'Value (£)':>10}")
print("-" * 36)
for name, w, v in zip(ITEM_NAMES, WEIGHTS, VALUES):
    print(f"{name:<10} {w:>12} {v:>10}")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  EXACT SOLUTION via DYNAMIC PROGRAMMING (for comparison)
# ─────────────────────────────────────────────────────────────────────────────

def knapsack_dp(weights, values, capacity):
    """
    Classic 0-1 Knapsack solved with dynamic programming.
    Returns (optimal_value, list_of_chosen_item_indices).
    Time complexity: O(N * capacity).
    """
    n = len(weights)
    # dp[i][w] = best value using first i items with weight limit w
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        for w in range(capacity + 1):
            # Don't take item i
            dp[i][w] = dp[i - 1][w]
            # Take item i (if it fits)
            if weights[i - 1] <= w:
                take = dp[i - 1][w - weights[i - 1]] + values[i - 1]
                if take > dp[i][w]:
                    dp[i][w] = take

    # Traceback to find which items were selected
    chosen = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(i - 1)  # item index (0-based)
            w -= weights[i - 1]
    chosen.reverse()

    return dp[n][capacity], chosen

dp_value, dp_items = knapsack_dp(WEIGHTS, VALUES, CAPACITY)
dp_weight = sum(WEIGHTS[i] for i in dp_items)

print(f"\n{'─'*60}")
print(f"  Exact (DP) optimal value : £{dp_value}")
print(f"  Exact (DP) total weight  : {dp_weight} kg")
print(f"  Items selected           : {[ITEM_NAMES[i] for i in dp_items]}")
print(f"{'─'*60}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  GA CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

POP_SIZE      = 120   # individuals per generation
N_GEN         = 100   # number of generations to run
CXPB          = 0.70  # probability that two selected parents mate
MUTPB         = 0.20  # probability that a given individual is mutated
INDPB         = 1.0 / N_ITEMS  # per-gene flip probability inside mutFlipBit
TOURNAMENT    = 3     # tournament selection size

# Penalty for violating the weight constraint.
# Each kg of excess weight costs as much as the most valuable item.
PENALTY_FACTOR = max(VALUES)

# ─────────────────────────────────────────────────────────────────────────────
# 4.  DEAP SETUP
# ─────────────────────────────────────────────────────────────────────────────

# We maximise a single objective (total value minus any penalty).
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

# Gene generator: each gene is a random bit (0 or 1)
toolbox.register("attr_bool", random.randint, 0, 1)

# Individual: a list of N_ITEMS bits
toolbox.register(
    "individual",
    tools.initRepeat,
    creator.Individual,
    toolbox.attr_bool,
    n=N_ITEMS,
)

# Population: a list of individuals
toolbox.register("population", tools.initRepeat, list, toolbox.individual)


def evaluate(individual):
    """
    Fitness function for the 0-1 Knapsack problem.

    Returns total value if the weight constraint is satisfied.
    If the individual is over capacity, a proportional penalty is applied.
    The penalty is strong enough that feasible solutions always outcompete
    infeasible ones with equal value — but infeasible individuals still carry
    gradient-like information (how far they are over the limit).
    """
    total_weight = sum(b * w for b, w in zip(individual, WEIGHTS))
    total_value  = sum(b * v for b, v in zip(individual, VALUES))

    if total_weight <= CAPACITY:
        return (float(total_value),)

    excess  = total_weight - CAPACITY
    penalty = excess * PENALTY_FACTOR
    return (float(total_value - penalty),)


toolbox.register("evaluate", evaluate)
toolbox.register("mate",     tools.cxTwoPoint)
toolbox.register("mutate",   tools.mutFlipBit, indpb=INDPB)
toolbox.register("select",   tools.selTournament, tournsize=TOURNAMENT)

# ─────────────────────────────────────────────────────────────────────────────
# 5.  STATISTICS AND LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────

stats = tools.Statistics(lambda ind: ind.fitness.values[0])
stats.register("max",  np.max)
stats.register("mean", np.mean)
stats.register("min",  np.min)

# Hall of Fame: remembers the single best individual ever seen
hof = tools.HallOfFame(1)

# We'll also track per-generation snapshots for the 2D visualisation
gen_snapshots  = []   # list of (weights_list, values_list) per generation
best_w_history = []   # best individual's total weight over generations
best_v_history = []   # best individual's total value over generations

# ─────────────────────────────────────────────────────────────────────────────
# 6.  CUSTOM EVOLUTION LOOP
#     (We write our own loop so we can capture snapshots each generation.
#      You could also use algorithms.eaSimple if you don't need snapshots.)
# ─────────────────────────────────────────────────────────────────────────────

pop = toolbox.population(n=POP_SIZE)

# Evaluate the initial population
fitnesses = list(map(toolbox.evaluate, pop))
for ind, fit in zip(pop, fitnesses):
    ind.fitness.values = fit

hof.update(pop)

# Record generation 0
record = stats.compile(pop)
logbook = tools.Logbook()
logbook.header = ["gen", "max", "mean", "min"]
logbook.record(gen=0, **record)

def snapshot(population):
    ws = [sum(b * w for b, w in zip(ind, WEIGHTS)) for ind in population]
    vs = [sum(b * v for b, v in zip(ind, VALUES))  for ind in population]
    return ws, vs

gen_snapshots.append(snapshot(pop))

best = hof[0]
best_w_history.append(sum(b * w for b, w in zip(best, WEIGHTS)))
best_v_history.append(sum(b * v for b, v in zip(best, VALUES)))

print(f"{'Gen':>5} | {'Max Value':>12} | {'Mean Fitness':>13} | {'Min Fitness':>11}")
print("-" * 50)
print(f"{0:>5} | {record['max']:>12.1f} | {record['mean']:>13.1f} | {record['min']:>11.1f}")

for gen in range(1, N_GEN + 1):
    # --- Selection ---
    offspring = toolbox.select(pop, len(pop))
    offspring = list(map(toolbox.clone, offspring))

    # --- Crossover ---
    for child1, child2 in zip(offspring[::2], offspring[1::2]):
        if random.random() < CXPB:
            toolbox.mate(child1, child2)
            del child1.fitness.values
            del child2.fitness.values

    # --- Mutation ---
    for mutant in offspring:
        if random.random() < MUTPB:
            toolbox.mutate(mutant)
            del mutant.fitness.values

    # --- Evaluate individuals with invalid fitness ---
    invalid = [ind for ind in offspring if not ind.fitness.valid]
    fitnesses = map(toolbox.evaluate, invalid)
    for ind, fit in zip(invalid, fitnesses):
        ind.fitness.values = fit

    # --- Replace population ---
    pop[:] = offspring
    hof.update(pop)

    # --- Record statistics ---
    record = stats.compile(pop)
    logbook.record(gen=gen, **record)

    gen_snapshots.append(snapshot(pop))
    best = hof[0]
    best_w_history.append(sum(b * w for b, w in zip(best, WEIGHTS)))
    best_v_history.append(sum(b * v for b, v in zip(best, VALUES)))

    if gen % 10 == 0 or gen == 1:
        print(f"{gen:>5} | {record['max']:>12.1f} | {record['mean']:>13.1f} | {record['min']:>11.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  DECODE AND REPORT THE BEST SOLUTION
# ─────────────────────────────────────────────────────────────────────────────

best_ind    = hof[0]
packed_idx  = [i for i, b in enumerate(best_ind) if b == 1]
ga_weight   = sum(WEIGHTS[i] for i in packed_idx)
ga_value    = sum(VALUES[i]  for i in packed_idx)
feasible    = ga_weight <= CAPACITY
gap_pct     = abs(dp_value - ga_value) / dp_value * 100

print(f"\n{'='*60}")
print(f"  GA RESULT")
print(f"{'='*60}")
print(f"  Items packed     : {[ITEM_NAMES[i] for i in packed_idx]}")
print(f"  Total weight     : {ga_weight} kg  (capacity: {CAPACITY} kg)")
print(f"  Total value      : £{ga_value}")
print(f"  Feasible         : {feasible}")
print(f"\n  Exact DP optimum : £{dp_value}")
print(f"  Optimality gap   : {gap_pct:.1f}%")
print(f"{'='*60}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

gens = [entry["gen"] for entry in logbook]
max_fit  = [entry["max"]  for entry in logbook]
mean_fit = [entry["mean"] for entry in logbook]
min_fit  = [entry["min"]  for entry in logbook]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Session 31 — GA for the 0-1 Knapsack Problem", fontsize=14, fontweight="bold")

# ── Panel 1: Fitness curve ────────────────────────────────────────────────
ax = axes[0]
ax.plot(gens, max_fit,  color="#2196F3", linewidth=2,   label="Max (best individual)")
ax.plot(gens, mean_fit, color="#4CAF50", linewidth=1.5, linestyle="--", label="Mean")
ax.plot(gens, min_fit,  color="#F44336", linewidth=1,   linestyle=":",  label="Min")
ax.axhline(dp_value, color="black", linewidth=1.5, linestyle="-.", label=f"DP optimum (£{dp_value})")
ax.set_xlabel("Generation")
ax.set_ylabel("Fitness (value, penalised)")
ax.set_title("Fitness Across Generations")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# ── Panel 2: 2D scatter — final population in (weight, value) space ───────
ax = axes[1]

# Plot snapshots at gen 0, gen N//2, and final generation in faded colours
for snap_idx, alpha, label in [
    (0,              0.15, "Gen 0"),
    (N_GEN // 2,     0.30, f"Gen {N_GEN // 2}"),
    (N_GEN,          0.85, f"Gen {N_GEN} (final)"),
]:
    ws, vs = gen_snapshots[snap_idx]
    colours = ["#F44336" if w > CAPACITY else "#2196F3" for w in ws]
    for w, v, c in zip(ws, vs, colours):
        ax.scatter(w, v, color=c, alpha=alpha, s=18, edgecolors="none")

# Capacity boundary
ax.axvline(CAPACITY, color="black", linewidth=1.5, linestyle="--", label=f"Capacity = {CAPACITY} kg")

# Mark the best GA solution
ax.scatter(ga_weight, ga_value, color="#FF9800", s=120, zorder=5,
           edgecolors="black", linewidths=1.2, label=f"GA best (£{ga_value})")

# Mark the DP optimum
ax.scatter(dp_weight, dp_value, color="black", s=120, marker="*", zorder=6,
           label=f"DP optimum (£{dp_value})")

feasible_patch   = mpatches.Patch(color="#2196F3", alpha=0.6, label="Feasible (final gen)")
infeasible_patch = mpatches.Patch(color="#F44336", alpha=0.6, label="Infeasible (final gen)")
ax.legend(handles=[feasible_patch, infeasible_patch,
                   mpatches.Patch(color="none", label=""),
                   mpatches.Patch(color="#FF9800", label=f"GA best (£{ga_value})"),
                   mpatches.Patch(color="black",   label=f"DP opt (£{dp_value})")],
          fontsize=7, loc="lower right")

ax.set_xlabel("Total Weight (kg)")
ax.set_ylabel("Total Value (£)")
ax.set_title("Population in (Weight, Value) Space")
ax.grid(True, alpha=0.3)

# ── Panel 3: Best individual's weight and value over generations ──────────
ax3 = axes[2]
ax3_twin = ax3.twinx()

ax3.plot(range(N_GEN + 1), best_w_history, color="#9C27B0", linewidth=2, label="Best weight (kg)")
ax3.axhline(CAPACITY, color="#9C27B0", linewidth=1, linestyle="--", alpha=0.6, label=f"Capacity ({CAPACITY} kg)")
ax3.set_xlabel("Generation")
ax3.set_ylabel("Weight (kg)", color="#9C27B0")
ax3.tick_params(axis="y", labelcolor="#9C27B0")

ax3_twin.plot(range(N_GEN + 1), best_v_history, color="#FF5722", linewidth=2, label="Best value (£)")
ax3_twin.axhline(dp_value, color="#FF5722", linewidth=1, linestyle="--", alpha=0.6, label=f"DP optimum (£{dp_value})")
ax3_twin.set_ylabel("Value (£)", color="#FF5722")
ax3_twin.tick_params(axis="y", labelcolor="#FF5722")

ax3.set_title("Best Individual's Weight & Value Over Time")

# Combine legends from both y-axes
lines1, labels1 = ax3.get_legend_handles_labels()
lines2, labels2 = ax3_twin.get_legend_handles_labels()
ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="lower right")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("session31_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved to session31_results.png")