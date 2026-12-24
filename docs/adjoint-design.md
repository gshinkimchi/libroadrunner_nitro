# Adjoint sensitivities: design

Status: steps 0 and 1 implemented (`Problem.gradient_method = 'adjoint'`); the timing study (step 2) is next. Date: 2026-12-23.

## Goal

The practical target (2026-12-23): the ARPA-H CIRCLE project has at most a 6-hour window to compute everything, on
a machine such as an AMD EPYC 9965/9966 (192 cores). Larger models will be the norm there.

Success is faster uncertainty estimation for larger models: profiles and the bootstrap of a large model giving
the same intervals in clearly less time than today. Both refit the model many times from near the best fit,
today with trust-region least squares and forward sensitivities. Adjoints help only through a gradient-based
method that needs no Jacobian, L-BFGS-B, so the test is profiles and bootstraps refitted with L-BFGS-B and
adjoint gradients against the present default, on the largest collection problems.

## Why

Larger models will be the norm. Today every gradient integrates forward sensitivities: one extra copy of the
model per estimated parameter, so the cost of a gradient grows with the number of parameters. Measured on
Smith_BMCSystBiol2013 (133 species, 367 reactions, 3 events, 25 estimated parameters, 62 measurements in 35
conditions; one core, at the best fit):

| | Time |
|---|---|
| objective (all 35 conditions) | 0.42 s |
| gradient, 1 free parameter | 2.5 s |
| gradient, 25 free parameters | 10.5 s (2.1 s fixed + 0.33 s per parameter) |

The forward sensitivities are already efficient (less than one simulation per parameter, the staggered direct
method as CVODES). The cost is structural: 25 parameters, 25 copies. An adjoint gradient costs one forward
simulation plus one backward one, independent of the number of parameters: roughly 3 to 5 simulations, here
about 1.5 to 2 s instead of 10.5.

Two limits on that gain, both measured on Smith (3 starts near the best fit, `benchmarks` scratch runs on Theo):

- An adjoint gives the gradient of the objective, not the Jacobian of the residuals. Trust-region least squares and
  Levenberg-Marquardt need the Jacobian (62 x 25 here); adjoints would need one backward run per residual, no
  saving. Adjoints pair with L-BFGS-B (and NUTS, Laplace's gradient checks).
- L-BFGS-B took 82 to 186 steps where trust-region took 34 to 74, and ended slightly worse (20922.24 to .34 against
  .15). So on Smith the net gain would be about 2x, not 5x. The gain grows with the number of parameters: at 100
  parameters forward costs about 4 times Smith's per step, adjoint about the same.

## Step 0, first and cheap: no sensitivities for parameters outside the dynamics

Every free parameter gets a forward sensitivity direction today, including those that only enter observables or
noise models (PEtab scale factors, offsets, sigmas). Their state sensitivities are identically zero, but each
direction still costs its linear solve and Jacobian product at every step. Smith has 9 such scale factors
(`sc_*`, in `observables.tsv` only):

| Free parameters | Gradient |
|---|---|
| the 16 kinetic only | 7.5 s |
| all 25 | 10.5 s |

So 29% of Smith's gradient (3.0 s of 10.5) is spent on zero directions. The fix is independent of adjoints and
helps every optimizer, the profiles and the bootstrap:

- When the problem is built, mark a free parameter dynamic if it can reach the model: it maps to a model parameter
  (`dir_ks`), or to an initial value or a pre-equilibration value through `pre_values`. The others are static.
- Integrate `nd = n_dynamic` directions (`sens_state(.., nd)`), with a map from free index to direction (or none).
- In the observable derivatives (`condition`, the `sv.out[(ti * nf + f) * nx + l]` reads), a static parameter's
  state sensitivity is zero; its direct terms (observable, noise, placeholders) are unchanged.
- Test: gradient identical to today's to the last bit on the collection gate (the zero directions contribute exact
  zeros), and Smith's gradient at about 7.5 s.

Done 2026-12-23 (cee150b). Gradients and residual Jacobians of 33 collection problems (all but Chen and
Froehlich), at the nominal parameters and 0.1 away, bit-identical before and after. One gradient on Theo (16
threads, single timings): Bachmann (113 free) 0.44 -> 0.06 s, Isensee (46) 0.77 -> 0.25 s, Raimundez (136)
5.7 -> 2.4 s, Smith (25) 1.7 -> 1.1 s (one core: 10.5 -> 8.4 s), Lang (294) 14.0 -> 11.5 s.

## The adjoint method

For one condition, states x(t), parameters p, dx/dt = f(x, p, t), x(t0) = x0(p), and an objective that is a sum over
measurement times t_k of terms g_k(x(t_k), p) (the negative log-likelihood's data terms). The adjoint lambda(t)
solves, backwards from the last measurement time to t0,

    d lambda / dt = -J(x(t), p, t)^T lambda,      J = df/dx,

with a jump at each measurement time, lambda(t_k-) = lambda(t_k+) + (dg_k/dx)^T, and lambda = 0 after the last.
The gradient is then

    dG/dp = sum_k dg_k/dp  +  integral_{t0}^{T} lambda^T (df/dp) dt  +  lambda(t0)^T dx0/dp.

The integral is a quadrature carried alongside the backward run (one accumulator per parameter, cheap: a
vector-matrix product per step, no linear solves). The cost per condition: the forward run (stored), one backward
run of a linear system of size nx, and the quadrature.

What the engine already has, and can reuse:

- `full_at_solver`: the Jacobian entries J at a point (and df/dp through the sensitivity tape, `sens_b`).
- BDF with a sparse LU (`factor`, `sparse_solve`) of (1/c) I - J.
- The direct derivative terms of observables and noise (`obs_d` in `condition`): the same dg_k/dx and dg_k/dp.
- Pre-equilibration and steady states with the implicit function theorem (`steady_state_sens`).

What is new:

1. **A transposed sparse solve.** The backward BDF solves ((1/c) I - J)^T. `sparse_solve` has no transposed form; add
   `sparse_solve_t` on the same LU (pivots and factors), or factor J^T directly (same pattern, transposed).
2. **The forward solution, available backwards.** The backward run needs x(t) at its own step times. Phase 1: store
   every accepted forward step (state and rates) and interpolate with cubic Hermite, as CVODES's adjoint module does.
   Memory: nx x steps x conditions doubles; for Smith about 133 x (a few thousand) x 35, tens of MB. Phase 2 if large
   models need it: checkpoints every N steps and recomputation between them.
3. **A backward integrator.** BDF on the linear adjoint system with the stored J (re-evaluated at the interpolated
   state, or stored per step), the jumps at measurement times as restarts (order 1, as at events today), the
   quadrature accumulated per step.
4. **Events.** Fixed-time events (the trigger depends on time only, as Smith's three) are planned (step 3b, added
   2026-12-23): at the event time the backward run restarts and lambda jumps by the transpose of the reset's
   Jacobian, lambda(t-) = (d x+/d x-)^T lambda(t+), with the parameters' share of the reset added to the gradient.
   State-triggered events, whose times depend on the parameters, also need the event-time sensitivity (Froehlich
   et al. 2017): not planned; such models fall back to forward sensitivities.
5. **Pre-equilibration and steady-state measurements.** At a steady state the adjoint is one linear solve,
   J^T lambda = -(dg/dx)^T (AMICI's steady-state adjoint), with the same fallback as now (integrate when Newton
   fails). The initial condition then carries lambda(t0) into the pre-equilibration's steady state the same way.
6. **Events, delays, algebraic rules**: such a model uses forward sensitivities whatever is asked, and says so.

## Interfaces

- `Problem` gains a choice of how gradients are computed: `'forward'`, `'adjoint'` or `'auto'` (default). `'auto'`
  starts as `'forward'`; once the timing study below has found the crossover, it picks adjoint for gradients of the
  objective above that number of dynamic parameters.
- The residual Jacobian (trust-region, Levenberg-Marquardt, Fisher, prediction bands) always uses forward
  sensitivities.
- The optimizers: `method='auto'` stays trust-region for least-squares problems until the study shows L-BFGS-B with
  adjoints winning on models of some size; then `'auto'` can switch by size. Users can choose either explicitly.
- Memory: the current refusal of problems that would need more than 8 GiB of forward-sensitivity workspace
  (`problem.rs`, "problems this size need adjoint sensitivities") becomes a switch to adjoint where it applies.
  Froehlich_CellSystems2018, deferred from the collection gate for this reason, becomes the large test case.
- C API: `fitSetOption(o, "gradient", "adjoint")`.

## Validation

AMICI is not available here (too hard to install), so the references are the engine's own:

1. Against forward sensitivities, which already matched AMICI's simulations and objectives on the collection
   (stage 4 gate, `benchmarks/results`): adjoint gradients of every problem the phase supports, at the nominal
   parameters and away from them, to the integration tolerance (`grad_all.py`-style before/after runs).
2. Against finite differences off the optimum (as the gate does now).
3. Fits, profiles and bootstraps: L-BFGS-B with adjoint gradients must reach the same optima and give the same
   intervals as with forward gradients (gradient error can upset its line search).

## Timing study, and the test of success

On the largest problems the phase supports (Raimundez 136 free parameters, Bachmann 113, Lucarelli 84, Beer 72,
Isensee 46, Smith 25, and Lang 294 once its features are covered):

1. time per gradient, forward against adjoint;
2. profiles of every parameter, and a bootstrap (200 replicates), refitted with trust-region and forward
   sensitivities (today's default) and with L-BFGS-B and adjoint gradients: total time, and the intervals.

Success: the second is clearly faster on the large problems with the same intervals (verdicts equal, ends within
a few per cent). Profile refits start next to the previous point and need few steps, which may favour L-BFGS-B
more than full fits do; the study will show. The result sets `'auto'`'s crossover (by number of dynamic
parameters) for the profiles' and the bootstrap's refits, and goes into the manual's section "When a run takes
too long".

## Plan and effort

Decided 2026-12-23: models with delays, algebraic rules or state-triggered events fall back to forward
sensitivities; fixed-time events were added back the same day (step 3b). Of the large collection problems none has events or algebraic rules:

| Needs | Problems |
|---|---|
| step 1 only (no events, no pre-equilibration) | Lang (294 free), Bachmann (113), Lucarelli (84), Beer (72), Giordano (50), Raia (39) |
| step 1 and pre-equilibration | Raimundez (136), Isensee (46), Zheng (46), Weber (36) |
| forward sensitivities (events) | Smith (25) |

| Step | Work | Gain |
|---|---|---|
| 0. Static parameters without directions | done (cee150b) | Bachmann 7x, Raimundez 2.4x, Smith 1.5x per gradient |
| 1. Transposed solve, stored forward run, backward Rodas4, quadrature; no events, no pre-equilibration | done (604f95e) | Lucarelli 3.5x, Lang 1.8x, Bachmann 1.6x per gradient |
| 2. Timing study on those six; `'auto'` for the profiles' and bootstrap's refits | days | the test of success |
| 3. Pre-equilibration and steady-state measurements | days | four more large problems |
| 3b. Events at fixed times (the trigger depends on time only: inputs switched on or off at set times) | done | Smith 2.3x per gradient (8.4 -> 3.7 s, one core) |
| 4. Checkpointing | if memory requires | the largest models |

Step 1 as built (2026-12-23): the backward pass is Rodas4, not BDF (one-step, so the jumps at measurement times
cost nothing), with steps clipped at the forward steps' starts. Of the six problems listed for step 1, Beer and
Giordano turned out to have switches in their rate laws and fall back to forward (`Problem.adjoint_coverage()`
names the reason per condition); switches are a candidate for a later step. Accuracy against forward
sensitivities (0.1 off the nominal parameters): median per-entry relative difference 1e-8 (Lang 7e-7), largest
4e-5 (Lang; unchanged by a 10x tighter backward run, so set by the forward solution both share) and 3e-4 on one
small Bachmann entry. Near an optimum, where the gradient is near zero, the absolute difference is what matters
(Lucarelli: 8e-5 on entries of 1e-2).

Step 3b as built (2026-12-24): events are recorded in the forward run with the state and parameters before
them, and undone backwards: lambda- = (dx+/dx-)^T lambda+, lambda+ . dx+/dp into the quadrature, with the
assignment derivatives from the switch tape the forward sensitivities use. Events that set parameters are
inputs: their new values must depend on nothing (checked from the tape), and below the event the parameters
in force before it are restored (Smith's Ins). A step cut short at an event keeps its polynomial's own reference
time: overwriting it with the event's time gave errors of 1e-6 to 1e-4; with it fixed, the test model with two
events agrees with forward sensitivities to 1e-10. Switches and triggers are checked per crossing during the run:
the backward pass refuses (forward sensitivities) only where a comparison whose time moves with the parameters
(a state's, or an estimated parameter's) crosses and an event fires or the rates jump. Smith's
piecewise(PI345P3 - basal, PI345P3 > basal, 0) depends on a state but is continuous, so Smith is covered:
35 of 35 conditions, gradient median per-entry difference 2e-8, largest 1.1e-6. Beer's step input at an estimated
time (piecewise(0, time - tau < 0, 1)) is correctly refused at its crossing in every condition. Giordano keeps
forward sensitivities (time breakpoints).

## Risks

- **Gradient accuracy.** Interpolated forward states and a separately controlled backward error make adjoint
  gradients less exact than forward ones; L-BFGS-B's line search notices. Tolerances for the backward run may need
  to be tighter than the forward run's.
- **Stiff adjoints.** The adjoint system is as stiff as the model; BDF handles it, but its step control is new code.
- **Events** are where adjoint codes are hardest to get right; phase 2b is the riskiest step.
- **The gain may be smaller than hoped** where L-BFGS-B needs many more steps than trust-region, as on Smith; the
  timing study decides, and forward sensitivities stay.

## Alternative kept in view

A matrix-free trust-region method (Steihaug conjugate gradients on the Gauss-Newton system) needs only products
J v (one forward directional sensitivity) and J^T u (one adjoint run) per inner iteration. It keeps least-squares
convergence (few outer steps) at a per-iteration cost independent of the number of parameters. Worth comparing in
the timing study once adjoints exist.
