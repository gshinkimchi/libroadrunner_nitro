/**
 * \file rrc_fit.h
 * \brief Parameter estimation in roadrunner_nitro: fitting models to data, a C API beside libroadrunner's headers.
 *
 * \note Provisional in 1.0: this API may still change in 1.x releases while it gains more use. The
 * libroadrunner-compatible API (rrc_api.h, rrc_utilities.h) is stable.
 *
 * Not part of libroadrunner: this header is roadrunner_nitro's own. libroadrunner's headers stay unchanged and
 * every function here is prefixed `fit` so it never clashes with their names.
 *
 * Conventions (as rrc_api.h):
 *  - Opaque handles (FitProblemHandle, FitOptionsHandle, FitResultHandle, FitProfileHandle, FitBootstrapHandle,
 *    FitPredictionHandle, FitSampleOptionsHandle, FitSampleHandle), each freed by its fitFree* function.
 *  - Vectors, matrices, string arrays and text returned here are owned by the caller and freed with
 *    freeVector / freeMatrix / freeStringArray / freeText (rrc_utilities.h). Matrices are row-major.
 *  - Errors: functions return false, NULL or -1; the message is in getLastError() (rrc_api.h).
 *  - Parameter vectors ("theta") hold the free (estimated) parameters, in the order fitGetFreeParameterIds gives,
 *    each on its own scale (lin, log or log10, from the parameter table).
 *  - The objective is the negative log-likelihood of the data (PEtab's convention, including the constant terms),
 *    plus the priors' negative log densities when parameters have priors.
 *
 * Covers: PEtab v1 and v2 problems, or a problem built here; normal and Laplace noise; lin/log/log10 observable
 * transformations and parameter scales; priors; condition overrides of parameters, initial values and compartment
 * sizes (sizes are fixed values, not estimated); observable and noise placeholders; pre-equilibration and
 * steady-state measurements (time INFINITY); models with events (not delayed ones); objective, exact gradient,
 * residuals, residual Jacobian and residual tables; local fits by trust-region reflective least squares,
 * Levenberg-Marquardt, L-BFGS-B or Nelder-Mead from Latin hypercube multistart, or a global method (particle swarm,
 * differential evolution, SHADE) followed by local polishing; Fisher-information intervals, profile likelihood,
 * the bootstrap, prediction bands, the Laplace approximation, and posterior sampling (adaptive Metropolis with
 * parallel tempering, or NUTS). What is not supported (delayed events, delays, algebraic rules) is refused
 * with an error, never ignored.
 *
 * A problem is compiled on first use (any fitGet*, objective, run or interval call) and recompiled after it
 * changes. A handle may be used from one thread at a time; the library itself runs work on all cores (option
 * "threads").
 */
#ifndef rrc_fitH
#define rrc_fitH

#include "rrc_exporter.h"
#include "rrc_types.h"

#if defined(__cplusplus)
namespace rrc
{
extern "C"
{
#endif

typedef void* FitProblemHandle;  /*!< a fitting problem */
typedef void* FitOptionsHandle;  /*!< optimizer options */
typedef void* FitResultHandle;   /*!< the result of fitRun */

/** \defgroup fit_problem Problem
 *  Build a fitting problem, or load one from PEtab, and query it.
 *  @{ */

/** Load a PEtab problem (version 1 or 2, read from the file) from its YAML file. NULL on error. */
C_DECL_SPEC FitProblemHandle rrcCallConv fitLoadPEtab(const char* yamlPath);

/** An empty problem on the model loaded in a RoadRunner instance (its SBML as loaded, with any edits since).
 *  The problem keeps its own copy: later changes to the instance do not affect it. */
C_DECL_SPEC FitProblemHandle rrcCallConv fitCreateProblem(RRHandle rr);

/** An empty problem on an SBML model given as text. */
C_DECL_SPEC FitProblemHandle rrcCallConv fitCreateProblemFromSBML(const char* sbml);

/** Add a parameter-table row. scale: "lin", "log" or "log10" (NULL: lin). Bounds and nominal value are linear
 *  values; an estimated parameter needs finite bounds (and lowerBound > 0 on log scales), a fixed one its nominal
 *  value. An id that is a model parameter, species or compartment overrides the model's value. Other ids can be
 *  used in observable and noise formulas and in conditions. */
C_DECL_SPEC bool rrcCallConv fitAddParameter(FitProblemHandle p, const char* id, const char* scale,
                                             double lowerBound, double upperBound, double nominalValue, bool estimate);

/** Set the prior of a parameter-table row already added: priorType is one of PEtab's prior types ("uniform",
 *  "normal", "laplace", "logNormal", "logLaplace", "parameterScaleUniform", "parameterScaleNormal",
 *  "parameterScaleLaplace"; NULL or "" removes the prior) with its two parameters a and b (uniform: lower, upper;
 *  normal and logNormal: mean, standard deviation; laplace and logLaplace: location, scale). The prior's negative
 *  log density is added to the objective. */
C_DECL_SPEC bool rrcCallConv fitSetParameterPrior(FitProblemHandle p, const char* id, const char* priorType, double a, double b);

/** Add an experimental condition: n (target, value) pairs. A target is a model parameter, a species (its
 *  initial value, in the species' units) or a compartment (its size: a number or a fixed parameter). A value is a number, a parameter-table id, or "" / "nan" (keep the
 *  model's value). n may be 0. */
C_DECL_SPEC bool rrcCallConv fitAddCondition(FitProblemHandle p, const char* id, int n, const char** targets, const char** values);

/** Add an observable. formula and noiseFormula use model symbols (species in their SBML units), parameter-table
 *  ids and time. transformation: "lin" | "log" | "log10" (NULL: lin); noiseDistribution: "normal" | "laplace"
 *  (NULL: normal). */
C_DECL_SPEC bool rrcCallConv fitAddObservable(FitProblemHandle p, const char* id, const char* formula, const char* noiseFormula,
                                              const char* transformation, const char* noiseDistribution);

/** Add n measurements of one observable in one condition at times (>= 0; INFINITY: at the steady state reached
 *  from the last finite time). */
C_DECL_SPEC bool rrcCallConv fitAddMeasurements(FitProblemHandle p, const char* conditionId, const char* observableId,
                                                int n, const double* times, const double* values);

/** As fitAddMeasurements, the simulation starting from the steady state of condition preequilibrationId (states
 *  that conditionId sets excepted). */
C_DECL_SPEC bool rrcCallConv fitAddPreequilibratedMeasurements(FitProblemHandle p, const char* preequilibrationId,
                                                               const char* conditionId, const char* observableId,
                                                               int n, const double* times, const double* values);

/** Integrator tolerances of every simulation (default rtol 1e-8, atol 1e-12). */
C_DECL_SPEC bool rrcCallConv fitSetTolerances(FitProblemHandle p, double rtol, double atol);

/** Free a problem. */
C_DECL_SPEC bool rrcCallConv fitFreeProblem(FitProblemHandle p);

/** Number of free parameters (compiles the problem). -1 on error. */
C_DECL_SPEC int rrcCallConv fitGetNumFreeParameters(FitProblemHandle p);

/** Ids of the free parameters, in theta order. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv fitGetFreeParameterIds(FitProblemHandle p);

/** Scales of the free parameters ("lin", "log", "log10"), in theta order. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv fitGetFreeParameterScales(FitProblemHandle p);

/** Lower bounds of the free parameters, on their scales, in theta order. */
C_DECL_SPEC RRVectorPtr rrcCallConv fitGetLowerBounds(FitProblemHandle p);

/** Upper bounds of the free parameters, on their scales, in theta order. */
C_DECL_SPEC RRVectorPtr rrcCallConv fitGetUpperBounds(FitProblemHandle p);

/** Nominal values of the free parameters, on their scales, in theta order. */
C_DECL_SPEC RRVectorPtr rrcCallConv fitGetNominalValues(FitProblemHandle p);

/** 1 if the problem is a least-squares problem (normal noise, noise independent of the state and of the free
 *  parameters): residuals, fitRun and Fisher intervals apply. 0 if not, -1 on error. */
C_DECL_SPEC int rrcCallConv fitIsLeastSquares(FitProblemHandle p);

/** Number of measurements (the length of residual vectors). -1 on error. */
C_DECL_SPEC int rrcCallConv fitGetNumMeasurements(FitProblemHandle p);

/** @} */

/** \defgroup fit_objective Objective, gradient and residuals
 *  For hosts with their own optimizer, and for diagnostics.
 *  @{ */

/** Negative log-likelihood at theta (n values) into *value. False if a simulation fails or the likelihood is
 *  undefined there (treat as a rejected point). */
C_DECL_SPEC bool rrcCallConv fitObjective(FitProblemHandle p, const double* theta, int n, double* value);

/** Gradient of the negative log-likelihood at theta (exact, forward sensitivities); the objective value goes to
 *  *value unless value is NULL. */
C_DECL_SPEC RRVectorPtr rrcCallConv fitGradient(FitProblemHandle p, const double* theta, int n, double* value);

/** Residuals (h(y) - h(measurement)) / sigma, in measurement order (least-squares problems). */
C_DECL_SPEC RRVectorPtr rrcCallConv fitResiduals(FitProblemHandle p, const double* theta, int n);

/** Jacobian of the residuals: measurements x free parameters. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitResidualJacobian(FitProblemHandle p, const double* theta, int n);

/** Simulated observable of every measurement at theta, in measurement order. */
C_DECL_SPEC RRVectorPtr rrcCallConv fitSimulateMeasurements(FitProblemHandle p, const double* theta, int n);

/** Residuals for diagnostics and plots at theta: one row per measurement, in measurement order, with columns
 *  [time, measurement, simulation, sigma, residual, standardized residual]. residual = measurement - simulation;
 *  standardized residual = (h(measurement) - h(simulation)) / sigma, h the observable's transformation (lin, log,
 *  log10). Data minus model (the usual sign for residual plots; fitResiduals, for least squares, is model minus
 *  data). Defined for every problem, not only least squares; when model and noise model fit the data, the
 *  standardized residuals scatter as N(0, 1) (normal noise). Time INFINITY: a steady-state measurement. With
 *  fitGetMeasurementObservableIds / fitGetMeasurementConditionIds to group the rows. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetResidualTable(FitProblemHandle p, const double* theta, int n);

/** The observable of every measurement, in measurement order. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv fitGetMeasurementObservableIds(FitProblemHandle p);

/** The simulation condition of every measurement, in measurement order. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv fitGetMeasurementConditionIds(FitProblemHandle p);

/** @} */

/** \defgroup fit_optimization Optimization
 *  Options, fitting runs and their results.
 *  @{ */

/** Options with defaults: n_starts 10, seed 0, threads 0 (all cores), ftol 1e-8, xtol 1e-8, gtol 1e-8 (L-BFGS-B:
 *  ftol 1e-12 and gtol 1e-8 unless set with fitSetOption), max_nfev 0(evaluations per local start; 0: 100 x free parameters for least squares, 50 000 for L-BFGS-B). */
C_DECL_SPEC FitOptionsHandle rrcCallConv fitCreateOptions(void);

/** Set an option by name: "n_starts", "seed", "threads", "ftol", "xtol", "gtol", "max_nfev"; for a global method
 *  also "population" (0: the method's default), "max_evals" (objective evaluations of the search; 0: 1000 per
 *  parameter, at least 10 000) and "polish" (0: return the search's best points unpolished; default 1). */
C_DECL_SPEC bool rrcCallConv fitSetOption(FitOptionsHandle o, const char* name, double value);

/** Search the whole box first with a global method: "pso" (particle swarm, SPSO-2011), "de" (differential
 *  evolution, DE/rand/1/bin) or "shade" (adaptive differential evolution); its n_starts best distinct points are
 *  then polished by the local method. NULL or "none": multistart only (the default). */
C_DECL_SPEC bool rrcCallConv fitSetGlobalMethod(FitOptionsHandle o, const char* method);

/** The local optimizer of each start: "auto" or NULL (the default: trust-region reflective least squares for
 *  least-squares problems, L-BFGS-B otherwise), "trf" (or "least_squares"), "lm" (or "levenberg-marquardt":
 *  Levenberg-Marquardt, least-squares problems only, each step projected back onto the bounds), "lbfgsb",
 *  "nelder-mead" (or "nm": derivative-free, any problem, Gao-Han adaptive coefficients and restarts, vertices kept
 *  within the bounds; max_nfev 0 means 2000 per parameter). The least-squares
 *  methods on a problem that is not least squares make fitRun fail with a message. */
C_DECL_SPEC bool rrcCallConv fitSetMethod(FitOptionsHandle o, const char* method);

/** Use theta (n values) as the first start; the other starts stay Latin hypercube samples. n = 0 clears it. */
C_DECL_SPEC bool rrcCallConv fitSetStartPoint(FitOptionsHandle o, const double* theta, int n);

/** Free options. */
C_DECL_SPEC bool rrcCallConv fitFreeOptions(FitOptionsHandle o);

/** Progress: called after each start finishes with (starts finished, total starts, best objective so far, user).
 *  Called from worker threads, one call at a time. Returning nonzero cancels: no new start begins, running
 *  starts stop after their current iteration, and every start keeps its best point. */
typedef int (*FitProgressCallback)(int finished, int total, double best, void* user);

/** Fit: multistart local fits (or a global search, then local polishing) with the options' methods (options NULL:
 *  defaults; callback NULL: none). For a given seed the result is the same, to the last bit, whatever the number
 *  of threads. NULL on error (for example a least-squares method on a problem that is not least squares). */
C_DECL_SPEC FitResultHandle rrcCallConv fitRun(FitProblemHandle p, FitOptionsHandle o, FitProgressCallback callback, void* user);

/** Number of starts in a result. -1 on error. */
C_DECL_SPEC int rrcCallConv fitGetNumStarts(FitResultHandle r);

/** Best parameters (theta order, on their scales); its objective to *value unless value is NULL. */
C_DECL_SPEC RRVectorPtr rrcCallConv fitGetBest(FitResultHandle r, double* value);

/** Every start, best first (ties in start order), one row each:
 *  [start index, objective, status, function evaluations, Jacobian evaluations, iterations, theta...].
 *  A start that failed has objective +inf. Status codes: see fitGetStatusMessage. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetStarts(FitResultHandle r);

/** The starting points, in the row order of fitGetStarts: starts x free parameters. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetStartPoints(FitResultHandle r);

/** Text for a status code (static: do not free). 0 failed at the start point, 1 evaluation budget used up,
 *  2 gradient small (gtol), 3 objective change small (ftol), 4 step small (xtol), 5 ftol and xtol, 6 cancelled,
 *  7 no further decrease along the search direction (L-BFGS-B). Codes 2-5 mean converged. */
C_DECL_SPEC const char* rrcCallConv fitGetStatusMessage(int status);

/** Free a result. */
C_DECL_SPEC bool rrcCallConv fitFreeResult(FitResultHandle r);

/** Information criteria of the best start, from the log-likelihood L of the data there (the objective without the
 *  priors), k estimated parameters and n measurements: AIC = 2k - 2 ln L, AICc = AIC + 2k(k+1)/(n-k-1) (NaN when
 *  n <= k + 1), BIC = k ln n - 2 ln L. NaN if the best start failed. Any pointer may be NULL. Lower is better; only
 *  differences between models fitted to the same data mean anything. */
C_DECL_SPEC bool rrcCallConv fitGetInformationCriteria(FitResultHandle r, double* aic, double* aicc, double* bic);

/** @} */

/** \defgroup fit_fisher Fisher-information intervals
 *  Wald intervals and covariance of a least-squares fit.
 *  @{ */

/** Fisher-information (Wald) intervals at theta for confidence level (e.g. 0.95), from the Gauss-Newton Hessian
 *  J^T J of the residuals. One row per free parameter: [theta, standard deviation, lower, upper, identifiable],
 *  on the parameter scales. A parameter along a direction of (numerically) zero curvature has identifiable 0 and
 *  infinite standard deviation and bounds. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitFisherIntervals(FitProblemHandle p, const double* theta, int n, double level);

/** Covariance (pseudo-inverse of J^T J) at theta: free parameters x free parameters, on the parameter scales. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitFisherCovariance(FitProblemHandle p, const double* theta, int n);

/** @} */

/** \defgroup fit_profile Profile likelihood
 *  Profiles and their intervals.
 *  @{ */

typedef void* FitProfileHandle;  /*!< the profiles of a fitting problem, freed by fitFreeProfile */

/** Profile likelihood of every free parameter from theta (an optimum, n values): each parameter held at values
 *  stepped away from the optimum, the others re-fitted, until the objective rises by the chi-square threshold
 *  for `level` (1.92 for 0.95). maxPoints: points per direction at most (0: 100). The callback, if given, is
 *  called after each walk (finished, total, lowest objective seen); nonzero cancels. NULL on error. */
C_DECL_SPEC FitProfileHandle rrcCallConv fitProfile(FitProblemHandle p, const double* theta, int n, double level, int maxPoints,
                                                    FitProgressCallback callback, void* user);

/** Number of profiles (the free parameters), -1 on error. */
C_DECL_SPEC int rrcCallConv fitGetNumProfiles(FitProfileHandle h);

/** The objective at the starting point, the threshold, and the lowest objective met on any profile if it is
 *  below the start (the start was not the optimum), else NaN. Any pointer may be NULL. */
C_DECL_SPEC bool rrcCallConv fitGetProfileInfo(FitProfileHandle h, double* fOpt, double* threshold, double* better);

/** Profile i as a matrix, one row per point in ascending order of the parameter: value (on its scale),
 *  objective, then every free parameter at that point. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetProfile(FitProfileHandle h, int i);

/** Profile i: the free-parameter index it profiles, the interval ends on the parameter's scale (NaN: open on that
 *  side), and why each side stopped (0 threshold crossed, 1 bound reached, 2 point budget used up, 3 re-fit
 *  failed, 4 cancelled; see fitGetProfileEndMessage). Identifiable when both ends are 0. Pointers may be NULL. */
C_DECL_SPEC bool rrcCallConv fitGetProfileInterval(FitProfileHandle h, int i, int* index, double* lower, double* upper,
                                                   int* endLower, int* endUpper);

/** Text for an end code of fitGetProfileInterval (static; do not free). */
C_DECL_SPEC const char* rrcCallConv fitGetProfileEndMessage(int code);

/** Free profiles. */
C_DECL_SPEC bool rrcCallConv fitFreeProfile(FitProfileHandle h);

/** @} */

/** \defgroup fit_bootstrap Bootstrap
 *  Parametric, residual and nonparametric bootstrap replicates and intervals.
 *  @{ */

typedef void* FitBootstrapHandle;  /*!< bootstrap replicates of a fitting problem, freed by fitFreeBootstrap */

/** Bootstrap from theta (a fit, n values): `replicates` data sets (0: 1000), each fitted again from theta.
 *  kind: "parametric" (data simulated from the fit with its noise model; NULL means this), "residual" (the fit plus
 *  its own standardized residuals, drawn with replacement) or "nonparametric"
 *  (measurements resampled with replacement). seed: the random seed (same seed, same result, whatever the number
 *  of threads). level: of the percentile intervals. The callback, if given, is called after each replicate;
 *  nonzero cancels. NULL on error. */
C_DECL_SPEC FitBootstrapHandle rrcCallConv fitBootstrap(FitProblemHandle p, const double* theta, int n, const char* kind,
                                                        int replicates, int seed, double level,
                                                        FitProgressCallback callback, void* user);

/** As fitBootstrap, choosing how each replicate is fitted. starts: local fits per replicate, from theta and
 *  starts - 1 Latin hypercube points within the bounds (1, or 0: theta only, as fitBootstrap). globalMethod: "pso",
 *  "de" or "shade" for a global search of the box per replicate, seeded with theta, its best point then polished
 *  (NULL or "": none); population and maxEvals as fitSetOption's (0: the method's defaults). The lowest objective of
 *  a fit that ended at a minimum is kept. A single local fit from theta misses a replicate whose best point lies
 *  elsewhere and loses fits that stall in flat valleys, both of which make the intervals too narrow; each option
 *  costs about that many fits per replicate. */
C_DECL_SPEC FitBootstrapHandle rrcCallConv fitBootstrapEx(FitProblemHandle p, const double* theta, int n, const char* kind,
                                                          int replicates, int seed, double level, int starts,
                                                          const char* globalMethod, int population, int maxEvals,
                                                          FitProgressCallback callback, void* user);

/** One row per replicate: objective on its data, status (as fitGetStatusMessage), then the estimate of every free
 *  parameter on its scale. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetBootstrapReplicates(FitBootstrapHandle h);

/** One row per free parameter: the fit, the median of the replicates, the interval's lower and upper ends (all on
 *  the parameter's scale), over the replicates that converged, and 1 if the fit is at a bound for that parameter
 *  (replicates then tend to stay there, so the interval can look narrow although the data do not determine it:
 *  check its profile), else 0. numFailed (may be NULL) receives how many replicates did not converge. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetBootstrapIntervals(FitBootstrapHandle h, int* numFailed);

/** Free bootstrap results. */
C_DECL_SPEC bool rrcCallConv fitFreeBootstrap(FitBootstrapHandle h);

/** @} */

/** \defgroup fit_prediction Predictions and prediction bands
 *  Chosen outputs at chosen times, and their linearized or ensemble bands.
 *  @{ */

typedef void* FitPredictionHandle;  /*!< chosen outputs at chosen times, freed by fitFreePrediction */

/** A prediction of problem p: each of nOutputs outputs at each of nTimes times in condition conditionId, started from
 *  the steady state of preequilibrationId (NULL or "": none). An output is an observable id of the problem or a formula
 *  over model symbols, e.g. "S1" or "S1 + 2*S2"; a time INFINITY is the steady state. Points run time-major:
 *  point k is time k / nOutputs, output k % nOutputs. Parameter vectors as the problem's (its free parameters, on
 *  their scales). The prediction is a copy: later changes to p do not affect it. NULL on error. */
C_DECL_SPEC FitPredictionHandle rrcCallConv fitCreatePrediction(FitProblemHandle p, const char* conditionId,
                                                                const char* preequilibrationId, int nOutputs,
                                                                const char** outputs, int nTimes, const double* times);

/** The outputs at theta: one row per time, [time, output 1, ..., output nOutputs]. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetPredictionValues(FitPredictionHandle h, const double* theta, int n);

/** Linearized bands at theta from cov, a covariance of theta (n x n, row-major; usually fitFisherCovariance of the
 *  fit): one row per point, [time, output index, value, standard deviation, lower, upper], with
 *  sd = sqrt(g' cov g), g the derivatives of the output, and the band value +/- z sd at confidence level. Fast;
 *  exact for a model linear in its parameters. Bands of the model output, without measurement noise. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetPredictionBandsLinear(FitPredictionHandle h, const double* theta, int n,
                                                                      const double* cov, double level);

/** Ensemble bands: the outputs simulated at each of `members` parameter vectors (thetas: members x n, row-major,
 *  e.g. the estimates of fitGetBootstrapReplicates); one row per point, [time, output index, median, lower, upper],
 *  the percentile interval at confidence level. numFailed (may be NULL) receives how many members failed to
 *  simulate (left out). With posterior draws as the members (the rows of fitGetSamples, or an evenly spaced subset
 *  of a few hundred to a thousand of them), the bands are credible bands of the model output. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetPredictionBandsEnsemble(FitPredictionHandle h, const double* thetas,
                                                                        int members, int n, double level, int* numFailed);

/** As fitGetPredictionBandsEnsemble, with the measurement noise added: each member's output at each point gets one
 *  draw of its observable's noise (normal or Laplace with the sigma the noise model gives at that member, on the
 *  observable's transformed scale), from seed (the same seed gives the same bands whatever the number of threads).
 *  The bands then cover new measurements; with posterior draws they are the posterior predictive bands, inside which
 *  about `level` of the data should lie when the model fits. Every output must be an observable of the problem (a
 *  formula has no noise model): NULL otherwise. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetPredictionBandsEnsembleNoise(FitPredictionHandle h, const double* thetas,
                                                                             int members, int n, double level,
                                                                             unsigned long long seed, int* numFailed);

/** Free a prediction. */
C_DECL_SPEC bool rrcCallConv fitFreePrediction(FitPredictionHandle h);

/** @} */

/** \defgroup fit_sampling Laplace approximation and posterior sampling (MCMC)
 *  The posterior, likelihood times priors, on the parameters' scales: as a Gaussian at the optimum, or sampled.
 *  A parameter without a prior is uniform within its bounds on its scale.
 *
 *  The usual sequence: fit first (fitRun), then sample with the chains started at the fit's optima:
 *  \code
 *  FitResultHandle r = fitRun(p, NULL, NULL, NULL);
 *  FitSampleOptionsHandle o = fitCreateSampleOptions();
 *  fitSetSampleStartsFromFit(o, r);
 *  FitSampleHandle s = fitSample(p, o, NULL, NULL);
 *  RRDoubleMatrixPtr summary = fitGetSampleSummary(s);      // and fitGetSampleDiagnostics: trust it?
 *  \endcode
 *  The optimizer finds the region of good fits in seconds; a sampler started elsewhere can take days to find it.
 *  @{ */

typedef void* FitSampleOptionsHandle;  /*!< sampling options, freed by fitFreeSampleOptions */
typedef void* FitSampleHandle;         /*!< a sampling run, freed by fitFreeSampleResult */

/** Laplace approximation at theta (an optimum, n values): the posterior as a Gaussian with covariance the inverse
 *  Hessian of the objective there (central differences of the exact gradient; priors included, so it works for
 *  estimated noise). One row per free parameter: [theta, standard deviation, lower, upper, determined], on the
 *  parameter scales; lower and upper are theta -/+ z sd at confidence level, clipped to the bounds. determined is 0
 *  for a parameter the data barely determine (on a direction whose curvature is below 1e-8 of the largest, or with
 *  a variance capped at the square of its bound range): its interval means nothing (check its profile).
 *  positiveDefinite (may be NULL) receives 1 when every direction curves upward (a proper minimum). */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitLaplace(FitProblemHandle p, const double* theta, int n, double level,
                                                     int* positiveDefinite);

/** The Laplace covariance at theta: free parameters x free parameters, on the parameter scales. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitLaplaceCovariance(FitProblemHandle p, const double* theta, int n);

/** Sampling options with defaults: method "metropolis", n 10 000 (NUTS 1000), 4 chains, 1 temperature (no
 *  tempering),
 *  max_temperature 1000, burn-in found automatically, thin 1, seed 0, threads 0 (all cores), level 0.95, equal-tailed
 *  intervals, NUTS warmup 1000, max_depth 10, target_accept 0.8, Laplace-shaped start on, no starting points (fit
 *  first). */
C_DECL_SPEC FitSampleOptionsHandle rrcCallConv fitCreateSampleOptions(void);

/** Set a sampling option by name:
 *  - "n": iterations per chain (NUTS: recorded draws after the warm-up);
 *  - "chains": independent chains (at least 2 for R-hat);
 *  - "temperatures": Metropolis, chains per parallel-tempering ladder (1, the default: plain adaptive Metropolis;
 *    more, e.g. 6: tempering, for separate regions of good fits, at that many times the cost); "max_temperature":
 *    the hottest (> 1);
 *  - "burn_in": iterations dropped from the start of each chain (-1, the default: the later of Geweke's test and
 *    the iteration by which every chain's log posterior has reached the median of the chains' second halves);
 *  - "thin": keep every thin-th iteration; "max_draws": at most this many recorded draws per chain (default
 *    1 000 000; 0: no limit): when a chain's store fills, every second draw is dropped and thin doubles, so memory
 *    stays bounded however long the run; "seed"; "threads" (0: all cores);
 *  - "level": credible level; "hpd": 1 for highest-density intervals instead of equal-tailed;
 *  - "warmup", "max_depth", "target_accept": NUTS's tuning iterations (not recorded), at most 2^max_depth steps
 *    per draw, and the acceptance its step size is tuned toward (raise to 0.95 when there are divergences);
 *  - "laplace": 1 (default) computes the Laplace approximation at the first starting point and uses its
 *    covariance as the first proposal shape (Metropolis) or the starting metric (NUTS); 0 learns them from scratch. */
C_DECL_SPEC bool rrcCallConv fitSetSampleOption(FitSampleOptionsHandle o, const char* name, double value);

/** The sampler: "metropolis" (or NULL; adaptive Metropolis inside parallel tempering, which can move between
 *  separate regions of good fits) or "nuts" (the No-U-Turn sampler on the exact gradients: far fewer, far less
 *  correlated draws on long, curved or correlated posteriors; no tempering). */
C_DECL_SPEC bool rrcCallConv fitSetSampleMethod(FitSampleOptionsHandle o, const char* method);

/** Starting points: nStarts rows of n values (row-major, the problem's free parameters on their scales), cycled
 *  over the chains. nStarts = 0 clears them. */
C_DECL_SPEC bool rrcCallConv fitSetSampleStarts(FitSampleOptionsHandle o, const double* thetas, int nStarts, int n);

/** Starting point from a fit: its best point, for every chain (as Python's Problem.sample). */
C_DECL_SPEC bool rrcCallConv fitSetSampleStartsFromFit(FitSampleOptionsHandle o, FitResultHandle r);

/** Free sampling options. */
C_DECL_SPEC bool rrcCallConv fitFreeSampleOptions(FitSampleOptionsHandle o);

/** Sample the posterior of p (options NULL: defaults). Without starting points it first runs a multistart fit
 *  (fitRun's defaults, the options' seed and threads) and starts at its optima. The callback, if given, is called
 *  about 100 times with (iterations done, iterations in this call (NUTS: warm-up included), mean acceptance,
 *  user); nonzero stops the run
 *  and keeps the draws so far. The same seed gives the same samples whatever the number of threads. NULL on
 *  error. Each Metropolis iteration costs at most chains x temperatures objective evaluations; each NUTS draw up
 *  to 2^max_depth gradients per chain. */
C_DECL_SPEC FitSampleHandle rrcCallConv fitSample(FitProblemHandle p, FitSampleOptionsHandle o, FitProgressCallback callback,
                                                  void* user);

/** n more iterations of every chain of run h, from where it stopped, on the same problem p: a new run over all
 *  iterations so far, identical to one run of the combined length (h stays valid). */
C_DECL_SPEC FitSampleHandle rrcCallConv fitContinueSample(FitProblemHandle p, FitSampleHandle h, int n,
                                                          FitProgressCallback callback, void* user);

/** The run's size: chains, recorded iterations per chain, burn-in dropped from each, burnInFailed 1 when no burn-in
 *  point was found (half of each chain was dropped: run longer), cancelled 1
 *  when the callback stopped it, and the objective (or gradient) evaluations. Any pointer may be NULL. */
C_DECL_SPEC bool rrcCallConv fitGetSampleInfo(FitSampleHandle h, int* chains, int* draws, int* burnIn, int* burnInFailed,
                                              int* cancelled, double* evaluations);

/** The draws after burn-in of all chains, chain after chain: rows x free parameters, on the parameter scales. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetSamples(FitSampleHandle h);

/** Chain c (0-based), every recorded iteration including the burn-in (for trace plots): one row per iteration,
 *  [log posterior, theta...]. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetSampleChain(FitSampleHandle h, int c);

/** One row per free parameter: [mean, median, standard deviation, lower, upper], the credible interval at the
 *  options' level, on the parameter scales. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetSampleSummary(FitSampleHandle h);

/** One row per free parameter: [R-hat, bulk ESS, tail ESS, flagged, determined]. R-hat (rank-normalised split,
 *  Vehtari et al. 2021) near 1 when the chains agree; ESS the effective number of independent draws for the
 *  centre and for the 5% and 95% quantiles. flagged 1: R-hat above 1.01 or an ESS below 100 per chain, so the
 *  summary of that parameter is not yet to be trusted (continue the run, or check its profile). determined: as
 *  fitLaplace's, from the Laplace approximation at the first starting point (1 when it was not computed). */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetSampleDiagnostics(FitSampleHandle h);

/** One row per chain: [acceptance, divergences, step size, mean tree depth]; the last three NUTS only (NaN for
 *  Metropolis). Divergences mean regions too curved for the step size: raise target_accept. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetSampleChainStats(FitSampleHandle h);

/** Metropolis with tempering: one row per chain, the swap acceptance rate of each adjacent pair of temperatures
 *  (coldest first); no columns for NUTS or one temperature. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv fitGetSampleSwapRates(FitSampleHandle h);

/** Free a sampling run. */
C_DECL_SPEC bool rrcCallConv fitFreeSampleResult(FitSampleHandle h);

/** @} */

#if defined(__cplusplus)
}   /* extern "C" */
}   /* namespace rrc */
#endif

#endif
