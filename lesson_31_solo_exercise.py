# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 15:32:36 2026

@author: taske
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 7
random.seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  PROBLEM DEFINITION   (provided — do not modify)
# ─────────────────────────────────────────────────────────────────────────────

N_ITEMS          = 20
WEIGHT_CAPACITY  = 60    # kg  — van weight limit
VOLUME_CAPACITY  = 80    # L   — van volume limit

random.seed(SEED)
WEIGHTS = [random.randint(2, 18) for _ in range(N_ITEMS)]
VOLUMES = [random.randint(3, 20) for _ in range(N_ITEMS)]
VALUES  = [random.randint(15, 120) for _ in range(N_ITEMS)]
ITEM_NAMES = [f"Parcel {i+1:02d}" for i in range(N_ITEMS)]

print("=" * 65)
print("  2D 0-1 Knapsack (Hard Invalidity) — Session 31 Exercise")
print("=" * 65)
print(f"\n  Weight capacity : {WEIGHT_CAPACITY} kg")
print(f"  Volume capacity : {VOLUME_CAPACITY} L")
print(f"  Number of items : {N_ITEMS}")
print(f"\n  {'Item':<12} {'Weight (kg)':>12} {'Volume (L)':>11} {'Value (£)':>10}")
print("  " + "-" * 48)
for name, w, vol, v in zip(ITEM_NAMES, WEIGHTS, VOLUMES, VALUES):
    print(f"  {name:<12} {w:>12} {vol:>11} {v:>10}")
print()

# ─────────────────────────────────────────────────────────────────────────────
# 2.  GA CONFIGURATION   (tune these as part of the exercise)
# ─────────────────────────────────────────────────────────────────────────────

POP_SIZE   = 150
N_GEN      = 120
CXPB       = 0.70
MUTPB      = 0.20
INDPB      = 1.0 / N_ITEMS
TOURNAMENT = 3

# ── TODO (Task 1a) ────────────────────────────────────────────────────────────
# Set PENALTY.
#
# In this problem a solution is INVALID if it exceeds EITHER the weight capacity
# OR the volume capacity — violating one constraint is just as unacceptable as
# violating both. There is no partial credit for being over in only one dimension.
#
# The penalty should be large enough that any infeasible solution is always
# beaten by any feasible one, regardless of how high its raw value is.
#
# Think about: what is the maximum possible value a solution could ever have?
# Your penalty for an invalid solution should exceed that value.
#
# Start with sum(VALUES) as a conservative upper bound.

PENALTY = None   # ← replace None with your chosen value

# ─────────────────────────────────────────────────────────────────────────────
# 3.  DEAP SETUP
# ─────────────────────────────────────────────────────────────────────────────

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_bool",   random.randint, 0, 1)
toolbox.register("individual",  tools.initRepeat, creator.Individual,
                 toolbox.attr_bool, n=N_ITEMS)
toolbox.register("population",  tools.initRepeat, list, toolbox.individual)


# ── TODO (Task 1b) ────────────────────────────────────────────────────────────
# Implement the evaluate() function for the TWO-CONSTRAINT problem.
#
# The rule is simple: if the solution exceeds EITHER the weight capacity OR the
# volume capacity (or both), it is entirely INVALID and receives a flat penalty
# of -PENALTY. There is no partial credit for being over in only one dimension.
#
# Requirements:
#   - Compute total_weight, total_volume, and total_value from the individual
#   - If total_weight <= WEIGHT_CAPACITY AND total_volume <= VOLUME_CAPACITY:
#       return (total_value,)
#   - Otherwise (any constraint violated):
#       return (-PENALTY,)
#
# This hard-invalid approach differs from the proportional penalty in the example
# script. Notice that the GA gets no "gradient" information about *how far*
# over the limit a solution is — invalid is invalid, period.
#
# Remember: DEAP requires fitness to be returned as a TUPLE, even for a single
# objective. Returning a plain float will raise a TypeError.

def evaluate(individual):
    """
    Fitness function for the 2D Knapsack with hard invalidity.
    Returns (total_value,) if feasible, or (-PENALTY,) if either constraint fails.
    """
    # ── your code here ──────────────────────────────────────────────────────
    raise NotImplementedError("implement evaluate() — see Task 1b above")


# ── TODO (Task 2) ─────────────────────────────────────────────────────────────
# Register the genetic operators in the toolbox.
#
# You need to register four things:
#   toolbox.register("evaluate", ...)   ← your evaluate function above
#   toolbox.register("mate", ...)       ← two-point crossover for binary strings
#   toolbox.register("mutate", ...)     ← bit-flip mutation; use INDPB
#   toolbox.register("select", ...)     ← tournament selection; use TOURNAMENT
#
# Look at session31_example.py lines 80-84 for reference.
# Do NOT change the operator names — the rest of the script depends on them.

# ── your code here ──────────────────────────────────────────────────────────
raise NotImplementedError("register operators in the toolbox — see Task 2 above")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  STATISTICS SETUP   (provided)
# ─────────────────────────────────────────────────────────────────────────────

stats = tools.Statistics(lambda ind: ind.fitness.values[0])
stats.register("max",  np.max)
stats.register("mean", np.mean)
stats.register("min",  np.min)

hof = tools.HallOfFame(1)

# Per-generation tracking for visualisation
gen_snapshots   = []   # (weight_list, volume_list, value_list) each generation
best_w_history  = []
best_vol_history = []
best_v_history  = []


def snapshot(population):
    ws   = [sum(b * w   for b, w   in zip(ind, WEIGHTS))  for ind in population]
    vols = [sum(b * vol for b, vol in zip(ind, VOLUMES))  for ind in population]
    vs   = [sum(b * v   for b, v   in zip(ind, VALUES))   for ind in population]
    return ws, vols, vs


# ─────────────────────────────────────────────────────────────────────────────
# 5.  EVOLUTION LOOP
# ─────────────────────────────────────────────────────────────────────────────

# ── TODO (Task 3) ─────────────────────────────────────────────────────────────
# Run the GA using algorithms.eaSimple.
#
# Steps:
#   a) Create a population:  pop = toolbox.population(n=POP_SIZE)
#
#   b) Call algorithms.eaSimple with:
#        pop, toolbox, cxpb=CXPB, mutpb=MUTPB, ngen=N_GEN,
#        stats=stats, halloffame=hof, verbose=True
#      Capture the return values as:  pop, logbook = algorithms.eaSimple(...)
#
#   c) After the loop, record one snapshot of the final population:
#        gen_snapshots.append(snapshot(pop))
#      (For the visualisation we only need the final generation here.)
#
# Note: eaSimple is simpler than the manual loop in the example script.
# It handles evaluation, selection, crossover, and mutation internally.

# ── your code here ──────────────────────────────────────────────────────────
raise NotImplementedError("run the GA — see Task 3 above")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  DECODE AND REPORT
# ─────────────────────────────────────────────────────────────────────────────

best_ind   = hof[0]
packed_idx = [i for i, b in enumerate(best_ind) if b == 1]
ga_weight  = sum(WEIGHTS[i] for i in packed_idx)
ga_volume  = sum(VOLUMES[i] for i in packed_idx)
ga_value   = sum(VALUES[i]  for i in packed_idx)

weight_ok = ga_weight <= WEIGHT_CAPACITY
volume_ok = ga_volume <= VOLUME_CAPACITY

print("\n" + "=" * 65)
print("  GA RESULT")
print("=" * 65)
print(f"  Parcels loaded   : {[ITEM_NAMES[i] for i in packed_idx]}")
print(f"  Total weight     : {ga_weight} kg  (limit: {WEIGHT_CAPACITY} kg)  {'✓' if weight_ok else '✗'}")
print(f"  Total volume     : {ga_volume} L   (limit: {VOLUME_CAPACITY} L)   {'✓' if volume_ok else '✗'}")
print(f"  Total value      : £{ga_value}")
print(f"  Fully feasible   : {weight_ok and volume_ok}")
print("=" * 65)

# ── TODO (Task 4) ─────────────────────────────────────────────────────────────
# Answer these reflection questions in comments below.
# Write at least 2–3 sentences per question.
#
# Q1. The example script uses a PROPORTIONAL penalty (the more over the limit,
#     the worse the fitness). This exercise uses a FLAT penalty (invalid is
#     invalid, full stop). What information does the GA lose with the flat
#     approach? When might the flat approach actually converge faster?
#
# Q2. Early in training, most random individuals will be invalid. With a flat
#     penalty they all receive the same fitness score. What does tournament
#     selection do when all competitors have equal fitness? How might this
#     affect diversity in the first few generations?
#
# Q3. With two constraints, the feasible region is a rectangle in
#     (weight, volume) space — solutions must sit inside BOTH limits.
#     Sketch (in words or ascii art) what this feasible region looks like,
#     and describe how the population should move through it over generations.

# Q1:
# ...

# Q2:
# ...

# Q3:
# ...

# ─────────────────────────────────────────────────────────────────────────────
# 7.  VISUALISATION   (provided — runs once the TODO tasks above are complete)
# ─────────────────────────────────────────────────────────────────────────────

# Extract logbook statistics
gens     = [entry["gen"]  for entry in logbook]
max_fit  = [entry["max"]  for entry in logbook]
mean_fit = [entry["mean"] for entry in logbook]
min_fit  = [entry["min"]  for entry in logbook]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Session 31 Exercise — Multi-Dimensional Knapsack GA", fontsize=13, fontweight="bold")

# ── Panel 1: Fitness curve ────────────────────────────────────────────────
ax = axes[0]
ax.plot(gens, max_fit,  color="#2196F3", linewidth=2,   label="Max fitness")
ax.plot(gens, mean_fit, color="#4CAF50", linewidth=1.5, linestyle="--", label="Mean fitness")
ax.plot(gens, min_fit,  color="#F44336", linewidth=1,   linestyle=":",  label="Min fitness")
ax.axhline(ga_value, color="orange", linewidth=1.5, linestyle="-.",
           label=f"Best found (£{ga_value})")
ax.set_xlabel("Generation")
ax.set_ylabel("Fitness (penalised value)")
ax.set_title("Fitness Across Generations")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# ── Panel 2: Final population — weight vs. value ──────────────────────────
ax = axes[1]
if gen_snapshots:
    ws, vols, vs = gen_snapshots[-1]
    # A solution is either fully feasible or entirely invalid — no middle ground
    colours = [
        "#2196F3" if (w <= WEIGHT_CAPACITY and vol <= VOLUME_CAPACITY) else "#F44336"
        for w, vol in zip(ws, vols)
    ]
    ax.scatter(ws, vs, c=colours, alpha=0.6, s=20, edgecolors="none")

ax.axvline(WEIGHT_CAPACITY, color="#9C27B0", linewidth=1.5, linestyle="--",
           label=f"Weight limit ({WEIGHT_CAPACITY} kg)")
ax.scatter(ga_weight, ga_value, color="black", s=150, zorder=5, marker="*",
           label=f"GA best (£{ga_value})")

import matplotlib.patches as mpatches
ax.legend(handles=[
    mpatches.Patch(color="#2196F3", label="Feasible (both constraints met)"),
    mpatches.Patch(color="#F44336", label="Invalid (either constraint broken)"),
    plt.Line2D([0], [0], marker="*", color="black", markersize=10,
               label=f"GA best (£{ga_value})", linestyle="None"),
], fontsize=7, loc="lower right")
ax.set_xlabel("Total Weight (kg)")
ax.set_ylabel("Total Value (£)")
ax.set_title("Final Population: Weight vs. Value")
ax.grid(True, alpha=0.3)

# ── Panel 3: Final population — volume vs. value ──────────────────────────
ax = axes[2]
if gen_snapshots:
    ws, vols, vs = gen_snapshots[-1]
    colours = [
        "#2196F3" if (w <= WEIGHT_CAPACITY and vol <= VOLUME_CAPACITY) else "#F44336"
        for w, vol in zip(ws, vols)
    ]
    ax.scatter(vols, vs, c=colours, alpha=0.6, s=20, edgecolors="none")

ax.axvline(VOLUME_CAPACITY, color="#009688", linewidth=1.5, linestyle="--",
           label=f"Volume limit ({VOLUME_CAPACITY} L)")
ax.scatter(ga_volume, ga_value, color="black", s=150, zorder=5, marker="*",
           label=f"GA best (£{ga_value})")
ax.legend(fontsize=7, loc="lower right")
ax.set_xlabel("Total Volume (L)")
ax.set_ylabel("Total Value (£)")
ax.set_title("Final Population: Volume vs. Value")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("session31_exercise_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved to session31_exercise_results.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  BONUS CHALLENGE (optional)
# ─────────────────────────────────────────────────────────────────────────────
#
# If you finish early, try one or more of the following:
#
# Bonus A — Multi-start analysis
#   Run the GA 5 times with different random seeds (1–5).
#   For each run, record the final best value and whether it is feasible.
#   Print a summary table. Is the GA consistent, or does it vary significantly?
#
# Bonus B — Feasibility rate tracking
#   Modify the evolution loop (switch from eaSimple to a manual loop like the
#   example script) to record, each generation, what fraction of the population
#   satisfies BOTH constraints. Plot this feasibility rate alongside the fitness
#   curve. At what generation does the population become mostly feasible?
#
# Bonus C — Greedy baseline
#   Implement a greedy heuristic: sort items by value/weight ratio (descending)
#   and add them one by one as long as both constraints are satisfied.
#   How does the greedy solution compare to the GA result?
#   Under what conditions does the greedy approach fail badly?