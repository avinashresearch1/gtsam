# Plan: substitute the fixed first pose in the QCQP

**Status:** for review. No code changes until this plan is approved. This file is only here for comments and will not be merged.

## Goal

`certify` should work directly on `QcqpProblem(graph)` when the graph has a hard prior on the first pose. Today it throws, because that prior is a linear constraint.

This PR is stacked on #17. It does not change how `certify` tests a solution.

## Method

The hard prior says x₀ = v, so the first pose is a known value and not a variable. Two loops remove it:

1. **Find it.** Go through the constraints and look for one kind: `I x = v` on a single variable. In a factor graph, only a hard `FrobeniusPrior` creates this.
2. **Substitute it.** Go through the costs again and replace x₀ by v. A binary cost between x₀ and x₁ becomes a unary cost on x₁. Then drop the constraints on x₀, which are the prior and its rotation constraints.

For one cost, let F be the fixed part with value v, and y the rest:

    0.5 x'Q x - g'x + c    becomes    0.5 y'Q_new y - g_new'y + c_new

    Q_new = Q_yy
    g_new = g_y - Q_yF v
    c_new = c - g_F'v + 0.5 v'Q_FF v

**Do we need more rounds?** Not for pose graphs. The costs that change become unary, and a unary cost does not fix its pose. Only a hard constraint between two poses could fix the next one, and GTSAM does not convert those to a QCQP: a hard `FrobeniusBetweenFactor` throws.

### Example

Take the circle example of #17, but make the target a variable x with a hard prior:

    minimize 0.5 |y - x|^2    subject to    x = (2, 0),  |y|^2 = 1

Substituting x gives `0.5 |y - (2, 0)|^2` with `|y|^2 = 1`, which is exactly the problem in #17. So y = (1, 0) is certified, and y = (-1, 0) is not.

### Why this is exact

Every feasible point has x₀ = v. Both problems therefore have the same solutions at the same cost, and a certificate for the smaller problem also holds for the full one.

`certify` still checks feasibility on the full problem. A candidate whose first pose is not at the prior fails there.

## Your earlier routine

It is the one from `borglab/gtsam#2844`, which has two versions:

| Version | Where it is | What happened |
|---|---|---|
| `ed3647fc1` | In the `QcqpProblem` constructor | Replaced after Frank's review |
| `06928638f` | Private functions in `LiftedSDPProblem.cpp` | On `develop` today |

Frank's objection was that the constructor removed the first pose from the QCQP. Callers had to take it out of the initial values and put it back into the solution.

The version on `develop` avoids that, and it is the better start. It takes a `QcqpProblem` and returns a smaller one, without changing the original. It only sits in the SDP file.

So the plan is to move it to `QcqpProblem` as a public method:

```cpp
/// Return the problem without its fixed variables. This problem does not change.
QcqpProblem substituteFixedVariables(Values* fixedVariables = nullptr) const;
```

The SDP and `certify` would both call it. The QCQP keeps its prior, so nothing changes for other optimizers.

### Trial

I ran today's routine, unchanged, on three of the saved noisy Pose3 rings, followed by `certify` from #17. This was outside the repository.

| Poses | Constraints | Unary costs | Result |
|---|---|---|---|
| 5 | 46 → 36 | 0 → 2 | Three starts reach the best solution, all certified |
| 54 | 487 → 477 | 0 → 2 | Two starts reach the best solution, both certified. One ends in a wrong solution and is rejected |
| 1000 | 9001 → 8991 | 0 → 2 | One start, which reaches the best solution, certified |

The costs of the full and the smaller problem agree to 1e-9. Substituting takes about 1 ms for 1000 poses.

## Commits

Line counts are estimates of main code, net.

| # | Change | Lines | Tests |
|---|---|---|---|
| 1 | Move the routine to `QcqpProblem`, and let the SDP call it | ~20, and 130 lines move | The example above. A ring with a hard prior keeps its cost, and the original problem does not change. `2x = 2v` does not fix x |
| 2 | Throw if a constraint links a fixed variable to another variable | ~10 | A hand-written problem with such a constraint |
| 3 | `certify` substitutes first | ~10 | A Pose3 ring with a hard prior: the solution is certified, and an extra turn is rejected. So is a candidate whose first pose is off the prior |

**Why commit 2:** today's routine drops every constraint that involves a fixed variable. That is right for constraints on that variable alone. For a constraint that also involves another variable, it would silently change the problem. No factor creates one, but a hand-written problem can.

## What callers will notice

- The candidate stays complete, with the first pose in it.
- `multipliers` has one entry for each constraint that is left, because those on the fixed pose are gone.
- Without a hard prior, nothing changes.

## One-time checks, not committed

- The 54-pose ring with all seven starts, straight from the factor graph. The verdicts should match those in #17, where a separate script substituted the first pose.
- The SDP tests before and after commit 1. They need a build with MOSEK. I have MOSEK available but have not built with it yet.

## Known limits

- Only `I x = v` counts as fixed. A prior on part of a pose still makes `certify` throw.
- `substituteFixedVariables` does not check that v is a valid pose. This does not affect `certify`, which checks the full problem first.

## Decision for you

**Should commit 1 move the routine, or copy it?**

- **Move (recommended).** There is one copy, and the PR adds about 40 lines. It does touch `LiftedSDPProblem.cpp`: the private functions go away and two calls change. Unlike the staircase change in `borglab/gtsam#3139`, the code moves as it is, and the SDP tests can confirm that.
- **Copy.** The SDP file stays as it is, but the PR adds about 170 lines, and 130 of them are duplicates.

I also considered a shortcut: keep the costs as they are, and delete the first pose's rows and columns from S and its entries from the gradient. That gives `certify` the same answer in fewer lines. I don't recommend it, because there would be no smaller QCQP to inspect or to use elsewhere.
