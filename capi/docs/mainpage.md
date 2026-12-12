# roadrunner_nitro C API reference {#mainpage}

roadrunner_nitro is a simulator for SBML models, written in Rust, with the same results and the same programming
interfaces as libroadrunner, plus parameter estimation and bifurcation analysis. This reference covers its C library: one shared library
(`roadrunner_nitro_c_api.dll` on Windows, `libroadrunner_nitro_c_api.so` on Linux, `.dylib` on macOS) with two APIs.

**Any language can use it.** The C API is designed to be language agnostic: plain C functions and types, opaque
handles, and no C++ objects, so any language that can call a C library can call roadrunner_nitro. For example C
and C++; Python (ctypes or cffi; roadrunner_nitro's own Python package doesn't need this, as it is built directly
on the Rust engine with PyO3); Julia (`ccall`); MATLAB (`loadlibrary`); R; C# and other .NET languages (P/Invoke);
Java (JNA or the Foreign Function API); Delphi and Free Pascal; Fortran (`ISO_C_BINDING`); Go (cgo); Rust; and
JavaScript in Node.js (through an FFI module).

**Why a second roadrunner?** libroadrunner, the C++ original, is widely used and will remain the workhorse for
simulating SBML models. roadrunner_nitro does not replace it: it is an extended version for work that goes beyond
simulation, starting with fitting models to data (parameter estimation, with exact gradients, uncertainty analysis
and PEtab support) and bifurcation analysis (how steady states and their stability change with a parameter).
Because it keeps libroadrunner's programming interfaces and
results, a program or workflow can move between the two without being rewritten: simulate with libroadrunner as
before, and use roadrunner_nitro where the extensions are needed.

| API | Headers | What it does | Status |
|-----|---------|--------------|--------|
| libroadrunner's C API | `rrc_api.h`, `rrc_types.h`, `rrc_utilities.h` | Load SBML, simulate, steady states, metabolic control analysis, stochastic simulation: the functions of libroadrunner's C wrapper, so programs written for libroadrunner work unchanged | Stable |
| Parameter estimation | `rrc_fit.h` (functions prefixed `fit`) | Fit models to data: PEtab problems or problems built in C, exact gradients, local and global optimizers, Fisher and profile-likelihood intervals, the bootstrap, prediction bands, the Laplace approximation and posterior sampling (MCMC) | Provisional in 1.0: may still change in 1.x |
| Bifurcation analysis | `rrc_bif.h` (functions prefixed `bif`) | Follow steady states in a parameter, with their stability; locate and classify folds, branch points and Hopf points; switch branches; fold and Hopf curves in two parameters; periodic orbits and their bifurcations; automatic diagrams | Provisional in 1.0: may still change in 1.x |
| Bode plots | `rrc_bode.h` (`bodeRun`) | The frequency response of a model at its steady state for Bode plots: gain (also in dB) and unwrapped phase of a species or reaction rate against a sinusoidal input on a parameter or boundary species, exact derivatives | Provisional in 1.0: may still change in 1.x |

The libroadrunner headers are verbatim copies of libroadrunner's (Apache License 2.0, (C) University of Washington)
and their descriptions are libroadrunner's; where those are wrong or need a warning, a note is added on the
function's page.

## Building and linking

Build the library from the repository root, then compile against `capi/include` and link the library:

    cargo build --release -p roadrunner_nitro_c_api

    cc -I capi/include myprogram.c -L target/release -lroadrunner_nitro_c_api -lm -o myprogram      (Linux, macOS)
    clang -I capi/include myprogram.c target/release/roadrunner_nitro_c_api.dll.lib -o myprogram.exe (Windows)

At run time the library must be found: on Windows put `target/release` on `PATH` (or copy the DLL next to the
program); on Linux and macOS add `-Wl,-rpath,<path to target/release>` or set `LD_LIBRARY_PATH` /
`DYLD_LIBRARY_PATH`.

## A first simulation

Load a model, simulate it, print the result, free everything:

~~~{.c}
#include <stdio.h>
#include "rrc_api.h"

int main(void) {
    RRHandle rr = createRRInstance();
    if (!loadSBMLFromFile(rr, "model.xml")) {
        printf("load failed: %s\n", getLastError());
        return 1;
    }
    RRCDataPtr result = simulateEx(rr, 0.0, 10.0, 11);       /* time 0 to 10, 11 points */
    if (!result) {
        printf("simulate failed: %s\n", getLastError());
        return 1;
    }
    for (int c = 0; c < result->CSize; c++) printf("%12s", result->ColumnHeaders[c]);
    printf("\n");
    for (int r = 0; r < result->RSize; r++) {
        for (int c = 0; c < result->CSize; c++) printf("%12.6g", result->Data[r * result->CSize + c]);
        printf("\n");
    }
    freeRRCData(result);
    freeRRInstance(rr);
    return 0;
}
~~~

Continue with \ref initialization "Initialization", \ref loadsave "Loading and saving models",
\ref simulation "Time-course simulation", \ref steadystate "Steady states" and \ref mca "Metabolic control analysis".

## A first fit

Estimate two rate constants from measurements, starting from a loaded model. The objective is the negative
log-likelihood of the data; parameter vectors hold the estimated parameters on their scales (here log10), in the
order of fitGetFreeParameterIds.

~~~{.c}
#include <math.h>
#include <stdio.h>
#include "rrc_api.h"
#include "rrc_fit.h"

int main(void) {
    RRHandle rr = createRRInstance();
    if (!loadSBMLFromFile(rr, "model.xml")) return 1;          /* a model with species S1, parameters k1, k2 */
    FitProblemHandle p = fitCreateProblem(rr);

    double times[8], s1[8];                                     /* the measurements of S1 */
    for (int i = 0; i < 8; i++) { times[i] = 1.0 + 2.0 * i; s1[i] = /* your data */ 0.0; }

    fitAddParameter(p, "k1", "log10", 1e-3, 1e3, 1.0, true);   /* id, scale, bounds, start, estimate */
    fitAddParameter(p, "k2", "log10", 1e-3, 1e3, 1.0, true);
    fitAddCondition(p, "c", 0, NULL, NULL);                     /* one experiment, the model as it is */
    fitAddObservable(p, "S1_obs", "S1", "0.1", "lin", "normal"); /* measured: S1, standard deviation 0.1 */
    fitAddMeasurements(p, "c", "S1_obs", 8, times, s1);

    FitOptionsHandle o = fitCreateOptions();                    /* defaults: 10 starts, all cores */
    FitResultHandle r = fitRun(p, o, NULL, NULL);
    if (!r) { printf("fit failed: %s\n", getLastError()); return 1; }
    double best;
    RRVectorPtr x = fitGetBest(r, &best);                       /* log10 k1, log10 k2 */
    printf("k1 = %g, k2 = %g, objective %g\n", pow(10, x->Data[0]), pow(10, x->Data[1]), best);

    RRDoubleMatrixPtr ci = fitFisherIntervals(p, x->Data, x->Count, 0.95);
    for (int k = 0; k < ci->RSize; k++)                         /* rows: theta, sd, lower, upper, identifiable */
        printf("  parameter %d: 95%% interval %g to %g (log10)\n", k, ci->Data[k * ci->CSize + 2], ci->Data[k * ci->CSize + 3]);

    freeMatrix(ci); freeVector(x);
    fitFreeResult(r); fitFreeOptions(o); fitFreeProblem(p); freeRRInstance(rr);
    return 0;
}
~~~

A PEtab problem replaces the problem-building calls with one: `FitProblemHandle p = fitLoadPEtab("problem.yaml");`.
The complete, tested program is `capi/examples/fit.c` in the repository.

The fitting API, page by page:

- \ref fit_problem "Problem": build a problem (parameters, conditions, observables, measurements) or load PEtab
- \ref fit_objective "Objective, gradient and residuals": for hosts with their own optimizer
- \ref fit_optimization "Optimization": options, local methods (fitSetMethod), global searches, results
- \ref fit_fisher "Fisher-information intervals", \ref fit_profile "Profile likelihood", \ref fit_bootstrap "Bootstrap"
- \ref fit_prediction "Predictions and prediction bands"
- \ref fit_sampling "Laplace approximation and posterior sampling (MCMC)": fit first, then sample from the fit's
  optima (the complete program: `capi/examples/sample.c`)

The page of rrc_fit.h describes what the fitting API covers and refuses.

## A first bifurcation diagram

Follow the steady states of a loaded model as one parameter varies, and list the bifurcations found. The run starts
from the steady state at the model's current values (the parameter's current value must lie in the range) and
leaves the model's values unchanged.

~~~{.c}
#include <stdio.h>
#include "rrc_api.h"
#include "rrc_bif.h"

int main(void) {
    RRHandle rr = createRRInstance();
    if (!loadSBMLFromFile(rr, "model.xml")) return 1;          /* a model with a parameter B */
    BifResultHandle r = bifRun(rr, "B", 1.0, 4.0, NULL);         /* B from 1 to 4, default settings */
    if (!r) { printf("failed: %s\n", getLastError()); return 1; }

    for (int k = 0; k < bifGetNumBifurcations(r); k++) {
        double value, l1;
        char* kind = bifGetBifurcation(r, k, &value, NULL);      /* "Fold", "BranchPoint", "Hopf" */
        char* cls = bifGetBifurcationClassification(r, k);       /* "supercritical", "subcritical", ... */
        printf("%s at B = %g %s", kind, value, cls);
        if (bifGetBifurcationCoefficient(r, k, "l1", &l1)) printf(" (l1 = %g)", l1);
        printf("\n");
        freeText(cls); freeText(kind);
    }
    for (int b = 0; b < bifGetNumBranches(r); b++) {            /* rows: B, every state, unstable directions */
        RRDoubleMatrixPtr m = bifGetBranch(r, b);
        printf("branch %d: %d points\n", b, m->RSize);
        freeMatrix(m);
    }
    bifFreeResult(r); freeRRInstance(rr);
    return 0;
}
~~~

Settings (branch switching, direction, step sizes, point limit) go in a BifOptionsHandle (bifCreateOptions,
bifSetOption).

The other analyses take the same settings handle and return the same kind of result:

- bifRunCurve: a curve of folds or Hopf points in two parameters, with the cusp, Bogdanov-Takens, zero-Hopf, Bautin
  and double Hopf points on it;
- bifRunCycles: the branch of periodic orbits from a Hopf point (or from a simulation, option "fromSimulation"),
  with each orbit's period and range, and its folds of cycles, period doublings and Neimark-Sacker points;
- bifRunCycleCurve: a curve of folds of cycles, period doublings or Neimark-Sacker points in two parameters;
- bifRunDiagram: the automatic diagram, every branch point switched at, optionally with the periodic orbits from
  every Hopf point, within budgets and a time limit.

A branch's matrix (bifGetBranch) has columns that depend on the run, named by bifGetBranchColumnIds: for orbits the
parameter, the period and each state's minimum and maximum over the orbit:

~~~{.c}
BifResultHandle r = bifRunCycles(rr, "B", 1.0, 4.0, NULL);      /* the orbits from the Hopf point */
RRStringArrayPtr cols = bifGetBranchColumnIds(r, 0);            /* "B", "period", "min(X)", ..., "max(X)", ... */
RRDoubleMatrixPtr m = bifGetBranch(r, 0);                       /* one row per orbit */
printf("first orbit: B = %g, period %g\n", m->Data[0], m->Data[1]);
freeMatrix(m); freeStringArray(cols); bifFreeResult(r);
~~~

The complete, tested program, on the Brusselator (its steady states, its Hopf curve and its periodic orbits), is
`capi/examples/bif.c` in the repository.

- \ref bif_run "Running an analysis": parameters, settings, bifRun, bifRunCurve, bifRunCycles, bifRunCycleCurve,
  bifRunDiagram
- \ref bif_result "Results": branches, bifurcations, normal-form coefficients, JSON

## Conventions

- **Handles** (RRHandle, FitProblemHandle, BifResultHandle, ...) are opaque; free each with its own function (freeRRInstance,
  fitFreeProblem, ...).
- **Ownership:** vectors, matrices, string arrays, result data and text returned by the library belong to the
  caller; free them with freeVector, freeMatrix, freeStringArray, freeRRCData and freeText.
- **Matrices** are row-major: element (row, col) is `Data[row * CSize + col]`.
- **Errors:** functions return false, NULL or -1, and getLastError() has the message.
- **Threads:** a handle may be used from one thread at a time; the fitting functions use all cores themselves
  (option `threads`).

## More

The user manual (`docs/manual` in the repository) explains the methods, with the same API used from Python.
