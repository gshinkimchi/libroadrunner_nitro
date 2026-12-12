/* Posterior sampling (MCMC) with roadrunner_nitro's fitting C API (rrc_fit.h), from C: fit first, then the Laplace
 * approximation, then sampling with the chains started at the fit (adaptive Metropolis, then NUTS), then credible
 * and posterior predictive bands from the draws. Exits 1 if a run has not converged, misses the parameters the data
 * were made from, or its predictive band misses the data, so it doubles as an end-to-end test.
 * Build and run from the repository folder:
 *
 *   cargo build --release -p roadrunner_nitro_c_api
 *   cc -I capi/include capi/examples/sample.c -L target/release -lroadrunner_nitro_c_api -lm \
 *      -Wl,-rpath,$PWD/target/release -o sample && ./sample
 *   (Windows, clang: clang -I capi/include capi/examples/sample.c target/release/roadrunner_nitro_c_api.dll.lib
 *    -o sample.exe, then run with target/release on PATH)
 *
 * The model of fit.c: X0 -> S1 (k1 * X0), S1 -> (k2 * S1); S1(t) = k1 X0 / k2 (1 - exp(-k2 t)), measured with
 * noise of standard deviation 0.5 at 12 times.
 */
#include <math.h>
#include <stdio.h>
#include "rrc_api.h"
#include "rrc_fit.h"

static const char *MODEL =
    "<?xml version='1.0' encoding='UTF-8'?>"
    "<sbml xmlns='http://www.sbml.org/sbml/level3/version2/core' level='3' version='2'><model id='m'>"
    "<listOfCompartments><compartment id='c' size='1' constant='true'/></listOfCompartments>"
    "<listOfSpecies>"
    "<species id='X0' compartment='c' initialConcentration='10' hasOnlySubstanceUnits='false' boundaryCondition='true' constant='false'/>"
    "<species id='S1' compartment='c' initialConcentration='0' hasOnlySubstanceUnits='false' boundaryCondition='false' constant='false'/>"
    "</listOfSpecies>"
    "<listOfParameters><parameter id='k1' value='0.5' constant='true'/><parameter id='k2' value='0.2' constant='true'/></listOfParameters>"
    "<listOfReactions>"
    "<reaction id='J1' reversible='false'><listOfReactants><speciesReference species='X0' stoichiometry='1' constant='true'/></listOfReactants>"
    "<listOfProducts><speciesReference species='S1' stoichiometry='1' constant='true'/></listOfProducts>"
    "<kineticLaw><math xmlns='http://www.w3.org/1998/Math/MathML'><apply><times/><ci>k1</ci><ci>X0</ci></apply></math></kineticLaw></reaction>"
    "<reaction id='J2' reversible='false'><listOfReactants><speciesReference species='S1' stoichiometry='1' constant='true'/></listOfReactants>"
    "<kineticLaw><math xmlns='http://www.w3.org/1998/Math/MathML'><apply><times/><ci>k2</ci><ci>S1</ci></apply></math></kineticLaw></reaction>"
    "</listOfReactions></model></sbml>";

/* a reproducible standard normal draw (a linear congruential generator and Box-Muller) */
static double normal(unsigned long long *s) {
    double u[2];
    for (int i = 0; i < 2; i++) {
        *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
        u[i] = ((*s >> 11) + 0.5) / 9007199254740992.0;
    }
    return sqrt(-2.0 * log(u[0])) * cos(6.283185307179586 * u[1]);
}

static int progress(int done, int total, double acceptance, void *user) {
    (void)user;
    if (done == total) printf("  %d iterations, mean acceptance %.2f\n", done, acceptance);
    return 0; /* nonzero would stop the run, keeping the draws so far */
}

static int fail(const char *what) {
    fprintf(stderr, "%s failed: %s\n", what, getLastError());
    return 1;
}

/* print a run's credible intervals and diagnostics; 1 if it converged and its intervals hold the truth */
static int report(FitProblemHandle p, FitSampleHandle s, const double *truth) {
    int chains, draws, burnIn, burnInFailed, cancelled;
    double evaluations;
    fitGetSampleInfo(s, &chains, &draws, &burnIn, &burnInFailed, &cancelled, &evaluations);
    printf("  %d chains x %d draws, burn-in %d, %.0f evaluations\n", chains, draws, burnIn, evaluations);
    RRDoubleMatrixPtr sum = fitGetSampleSummary(s), dg = fitGetSampleDiagnostics(s);
    RRStringArrayPtr ids = fitGetFreeParameterIds(p);
    int ok = 1;
    for (int i = 0; i < sum->RSize; i++) {
        const double *u = sum->Data + 5 * i, *d = dg->Data + 5 * i;
        int holds = u[3] <= log10(truth[i]) && log10(truth[i]) <= u[4];
        printf("  %s median %.5g, 95%% credible interval [%.5g, %.5g]  R-hat %.3f  ESS %.0f%s%s\n", ids->String[i],
               pow(10, u[1]), pow(10, u[3]), pow(10, u[4]), d[0], d[1], d[3] ? "  (not converged: run longer)" : "",
               d[4] ? "" : "  (poorly determined)");
        ok = ok && !d[3] && holds;
    }
    RRDoubleMatrixPtr cs = fitGetSampleChainStats(s);
    if (!isnan(cs->Data[1])) /* NUTS */
        printf("  divergences %.0f, mean tree depth %.1f\n", cs->Data[1], cs->Data[3]);
    freeMatrix(cs);
    freeStringArray(ids);
    freeMatrix(dg);
    freeMatrix(sum);
    return ok;
}

int main(void) {
    const double truth[2] = {0.8, 0.3}; /* k1, k2 */
    unsigned long long seed = 7;
    double times[12], s1[12];
    for (int i = 0; i < 12; i++) {
        times[i] = 1.0 + 2.0 * i;
        s1[i] = truth[0] * 10.0 / truth[1] * (1.0 - exp(-truth[1] * times[i])) + 0.5 * normal(&seed);
    }

    FitProblemHandle p = fitCreateProblemFromSBML(MODEL);
    if (!p) return fail("fitCreateProblemFromSBML");
    if (!fitAddParameter(p, "k1", "log10", 1e-3, 1e3, 1.0, true)
        || !fitAddParameter(p, "k2", "log10", 1e-3, 1e3, 1.0, true)
        || !fitAddCondition(p, "c", 0, NULL, NULL)
        || !fitAddObservable(p, "S1_obs", "S1", "0.5", "lin", "normal")
        || !fitAddMeasurements(p, "c", "S1_obs", 12, times, s1))
        return fail("building the problem");

    /* 1. fit: the optimizer finds the region of good fits */
    FitResultHandle r = fitRun(p, NULL, NULL, NULL);
    if (!r) return fail("fitRun");
    double best;
    RRVectorPtr x = fitGetBest(r, &best);
    printf("best fit: k1 = %.5g, k2 = %.5g (objective %.6g)\n", pow(10, x->Data[0]), pow(10, x->Data[1]), best);

    /* 2. the Laplace approximation there: a Gaussian posterior, and which parameters the data determine */
    int pd;
    RRDoubleMatrixPtr lap = fitLaplace(p, x->Data, x->Count, 0.95, &pd);
    if (!lap) return fail("fitLaplace");
    printf("Laplace: k1 in [%.5g, %.5g], k2 in [%.5g, %.5g]%s\n", pow(10, lap->Data[2]), pow(10, lap->Data[3]),
           pow(10, lap->Data[7]), pow(10, lap->Data[8]), pd ? "" : " (not a proper minimum)");
    freeMatrix(lap);

    /* 3. sample, the chains started at the fit's optima */
    FitSampleOptionsHandle o = fitCreateSampleOptions();
    fitSetSampleStartsFromFit(o, r);
    fitSetSampleOption(o, "seed", 1);
    printf("adaptive Metropolis:\n");
    FitSampleHandle s = fitSample(p, o, progress, NULL);
    if (!s) return fail("fitSample");
    int ok = report(p, s, truth);

    printf("NUTS:\n");
    fitSetSampleMethod(o, "nuts");
    FitSampleHandle u = fitSample(p, o, progress, NULL);
    if (!u) return fail("fitSample (nuts)");
    ok = report(p, u, truth) && ok;

    /* 4. bands from the posterior: S1 at the data times simulated at 500 evenly spaced draws of the Metropolis run;
     *    the credible band of the model curve, then the posterior predictive band (the measurement noise added),
     *    which should hold about 95% of the data */
    RRDoubleMatrixPtr all = fitGetSamples(s);
    int m = 500 < all->RSize ? 500 : all->RSize, nf = all->CSize;
    double thin[500 * 2];
    for (int k = 0; k < m; k++) {
        int row = (int)((double)k * (all->RSize - 1) / (m - 1) + 0.5);
        for (int j = 0; j < nf; j++) thin[k * nf + j] = all->Data[row * nf + j];
    }
    const char *outs[1] = {"S1_obs"};
    FitPredictionHandle pr = fitCreatePrediction(p, "c", NULL, 1, outs, 12, times);
    if (!pr) return fail("fitCreatePrediction");
    RRDoubleMatrixPtr cred = fitGetPredictionBandsEnsemble(pr, thin, m, nf, 0.95, NULL);
    RRDoubleMatrixPtr pp = fitGetPredictionBandsEnsembleNoise(pr, thin, m, nf, 0.95, 3, NULL);
    if (!cred || !pp) return fail("posterior bands");
    int inside = 0;
    printf("bands from %d posterior draws (time: data, 95%% credible band, 95%% posterior predictive band):\n", m);
    for (int i = 0; i < 12; i++) {
        const double *c = cred->Data + 5 * i, *q = pp->Data + 5 * i;
        inside += q[3] <= s1[i] && s1[i] <= q[4];
        if (i % 3 == 0)
            printf("  t %4.0f: %6.3f  [%6.3f, %6.3f]  [%6.3f, %6.3f]\n", times[i], s1[i], c[3], c[4], q[3], q[4]);
        ok = ok && q[3] < c[3] && c[4] < q[4]; /* the noise widens the band */
    }
    printf("  %d of 12 data points inside the posterior predictive band\n", inside);
    ok = ok && inside >= 10;
    freeMatrix(pp);
    freeMatrix(cred);
    fitFreePrediction(pr);
    freeMatrix(all);

    printf(ok ? "converged, the credible intervals hold the true parameters, and the predictive band holds the data\n"
              : "FAILED\n");
    fitFreeSampleResult(u);
    fitFreeSampleResult(s);
    fitFreeSampleOptions(o);
    freeVector(x);
    fitFreeResult(r);
    fitFreeProblem(p);
    return ok ? 0 : 1;
}
