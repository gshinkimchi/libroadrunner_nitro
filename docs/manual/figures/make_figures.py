"""Make the figures of the user manual from the examples in the text.

    python docs/manual/figures/make_figures.py [path/to/Boehm_JProteomeRes2014/problem.yaml]

Needs roadrunner_nitro and matplotlib. Each figure is written as a PDF beside this script and included in the
manual with \\includegraphics. The code of each figure is the example of the manual, plus the lines that save it.
The profile and bootstrap figures use the Boehm et al. (2014) problem of the PEtab Benchmark Collection
(https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab, problems/Boehm_JProteomeRes2014/v1); without
its path they are skipped.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import roadrunner_nitro as rn
from roadrunner_nitro import fit

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = (5.5, 3.4)

FIRST_MODEL = """
    J1: $X0 -> S1; k1*X0
    J2: S1 -> ;    k2*S1
    X0 = 10; S1 = 0; k1 = 1; k2 = 1
"""
FIRST_DATA = {'time': [0, 2, 4, 6, 8, 10, 15, 20, 25, 30],
              'S1':   [0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6]}


def save(name, size=SIZE, crop=False):
    fig = plt.gcf()
    fig.set_size_inches(*size)
    fig.tight_layout()
    # crop: trim the empty margin matplotlib leaves around 3-D axes
    fig.savefig(os.path.join(HERE, name + '.pdf'), **({'bbox_inches': 'tight', 'pad_inches': 0.35} if crop else {}))
    plt.close('all')
    print('wrote', name + '.pdf')


def time_course():
    """Section 3.2: a time course of the linear pathway."""
    r = rn.RoadRunner(rn.antimony_to_sbml('''
        J1: $X0 -> S1; k1*X0
        J2: S1 -> S2;  k2*S1
        J3: S2 -> ;    k3*S2
        X0 = 10; k1 = 0.5; k2 = 0.2; k3 = 0.4
    '''))
    r.simulate(0, 30, 301, ['time', 'S1', 'S2'])
    r.plot(show=False)
    plt.xlabel('time')
    plt.legend()
    save('time_course')


def first_fit():
    """Section 4.1.1: the first fit."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    result.plot()
    save('first_fit')


def residuals():
    """Section 4.1.x: residuals of the first fit, against time and as a normal quantile plot."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    _, (a, b) = plt.subplots(1, 2)
    result.plot_residuals(ax=a)
    result.plot_residuals(kind='qq', standardized=True, ax=b)
    save('residuals', (9.0, 3.4))


def bands():
    """Section 4.1.x: the first fit with its 95% prediction band."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    result.plot(bands='linear')
    save('bands')


def two_species():
    """Section 4.1.7: two measured species."""
    nan = float('nan')
    model = """
        J1: $X0 -> S1; k1*X0
        J2: S1 -> S2;  k2*S1
        J3: S2 -> ;    k3*S2
        X0 = 10; S1 = 0; S2 = 0; k1 = 1; k2 = 1; k3 = 1
    """
    data = {'time': [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
            'S1':   [0.04, 9.85, 14.1, 15.58, 16.05, 16.59, 16.98, 16.92, 16.44, 16.28, 16.48],
            'S2':   [0.01, 3.91, 12.91, nan, 27.87, 33.38, 37.62, 40.99, 43.53, 44.93, 46.68]}
    result = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
    result.plot()
    save('two_species')


def damped_cosine():
    """Section 4.2: fitting a function."""
    t = np.linspace(0, 10, 100)
    rng = np.random.default_rng(1)
    y = (1 - 0.5 + 0.5 * np.cos(4.0 * t)) * np.exp(-0.3 * t) + rng.normal(0, 0.02, t.size)
    model = """
        y := (1 - a + a*cos(k*time)) * exp(-b*time)
        a = 0.2; k = 3.0; b = 0.1
    """
    result = fit.fit_model(model, {'time': t, 'y': y}, {'a': (0, 1, 0.2), 'k': (0, 20, 3.0), 'b': (0, 5, 0.1)})
    result.plot()
    save('damped_cosine')


def against_x():
    """Section 4.3: a rate curve and a dose-response, side by side."""
    _, (ax1, ax2) = plt.subplots(1, 2)
    S = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    v = [0.344, 0.596, 1.01, 1.294, 1.627, 1.832, 1.889, 1.969]
    r1 = fit.fit_model('v := Vmax*S/(Km + S); Vmax = 1; Km = 1; S = 1', {'S': S, 'v': v}, ['Vmax', 'Km'], x='S')
    r1.plot(ax=ax1)
    ax1.set_title('a formula: Michaelis-Menten rate')
    model = """
        J1: -> P; Vm*L/(K + L)
        J2: P -> ; kd*P
        Vm = 1; K = 1; kd = 0.5; L = 0; P = 0
    """
    L = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    P = [0.15, 0.41, 1.05, 2.72, 4.73, 6.65, 7.45, 7.9]
    r2 = fit.fit_model(model, {'L': L, 'P': P}, ['Vm', 'K'], x='L')
    r2.plot(ax=ax2)
    ax2.set_title('a steady state: dose-response')
    save('against_x', (7.5, 3.2))


def compare_models():
    """Section 4.8: first-order against Michaelis-Menten degradation on the first fit's data."""
    mm = """
        J1: $X0 -> S1; k1*X0
        J2: S1 -> ;    Vm*S1/(Km + S1)
        X0 = 10; S1 = 0; k1 = 1; Vm = 5; Km = 10
    """
    linear = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    saturating = fit.fit_model(mm, FIRST_DATA, ['k1', 'Vm', 'Km'])
    plt.plot(FIRST_DATA['time'], FIRST_DATA['S1'], 'o', color='k', label='S1 data')
    for res, name, style in [(linear, 'first order', '-'), (saturating, 'Michaelis-Menten', '--')]:
        sim = np.asarray(res.simulate())
        plt.plot(sim[:, 0], sim[:, 1], style, label=f'{name} (AICc {res.aicc:.1f})')
    plt.xlabel('time')
    plt.legend()
    save('compare_models')


def basics_normal():
    """Chapter 2: the normal density, with one standard deviation and the 68% and 95% regions marked."""
    x = np.linspace(-4, 4, 801)
    p = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    ax = plt.gca()
    ax.plot(x, p, color='C0', lw=2)
    w = np.abs(x) <= 1.96
    ax.fill_between(x[w], p[w], color='C0', alpha=0.15, label='within 1.96 standard deviations: 95%')
    w = np.abs(x) <= 1
    ax.fill_between(x[w], p[w], color='C0', alpha=0.35, label='within 1 standard deviation: 68%')
    ax.axvline(0, color='k', lw=0.8, ls=':')
    top = 1 / np.sqrt(2 * np.pi)
    h = np.exp(-0.5) / np.sqrt(2 * np.pi)      # the density one standard deviation from the mean
    ax.annotate('', xy=(-1, h), xytext=(0, h), arrowprops=dict(arrowstyle='<->', lw=1.2))
    ax.annotate('', xy=(1, h), xytext=(0, h), arrowprops=dict(arrowstyle='<->', lw=1.2))
    ax.text(-0.5, h + 0.012, r'$\sigma$', ha='center', fontsize=12)
    ax.text(0.5, h + 0.012, r'$\sigma$', ha='center', fontsize=12)
    ax.text(0.08, top + 0.01, r'mean $\mu$', fontsize=10)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticklabels([r'$\mu-3\sigma$', r'$\mu-2\sigma$', r'$\mu-\sigma$', r'$\mu$', r'$\mu+\sigma$',
                        r'$\mu+2\sigma$', r'$\mu+3\sigma$'])
    ax.set_ylim(0, top * 1.18)
    ax.set_xlim(-4, 4)
    ax.set_ylabel('probability density')
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    save('basics_normal', (6.0, 3.2))


LINE_X = np.arange(0.0, 11.0)          # chapter 2: x = 0, 1, ..., 10


def line_data():
    """Chapter 2: points scattered about the line y = 1 + 0.8 x, noise of standard deviation 0.6."""
    rng = np.random.default_rng(2)      # a typical draw: its scatter (s = 0.69) is close to the true 0.6
    return LINE_X, 1.0 + 0.8 * LINE_X + rng.normal(0, 0.6, LINE_X.size)


def basics_line():
    """Section 2.1: a straight line fitted by least squares, with the residuals drawn."""
    x, y = line_data()
    b, a = np.polyfit(x, y, 1)                     # slope, intercept
    fitted = a + b * x
    ssr = float(np.sum((y - fitted) ** 2))
    print(f'  line: a = {a:.4f}, b = {b:.4f}, S = {ssr:.4f}; data y = {np.round(y, 2).tolist()}')
    xs = np.linspace(-0.3, 10.3, 2)
    plt.plot(xs, a + b * xs, color='C0', label=f'fitted line, y = {a:.2f} + {b:.2f} x')
    plt.vlines(x, fitted, y, color='C3', lw=1.2, label='residuals')
    plt.plot(x, y, 'o', color='k', label='data')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    save('basics_line')


def basics_sigma():
    """Section 2.2: estimating the measurement error. For the straight line at its best fit, the two terms of the
    negative log-likelihood against sigma, and their sum, which is lowest at sigma = sqrt(S/n)."""
    x, y = line_data()
    n = x.size
    b, a = np.polyfit(x, y, 1)
    S = float(((y - a - b * x) ** 2).sum())
    sig = np.linspace(0.25, 2.0, 400)
    first = n / 2 * np.log(2 * np.pi * sig ** 2)
    second = S / (2 * sig ** 2)
    best = np.sqrt(S / n)
    plt.plot(sig, first, color='C1', lw=1.4, label=r'$\frac{n}{2}\ln(2\pi\sigma^2)$: rises with $\sigma$')
    plt.plot(sig, second, color='C2', lw=1.4, label=r'$S/(2\sigma^2)$: falls with $\sigma$')
    plt.plot(sig, first + second, color='C0', lw=2.0, label=r'$-\ln L$, their sum')
    plt.axvline(best, color='0.4', lw=1, ls='--')
    plt.annotate(f'lowest at $\\sigma = \\sqrt{{S/n}} = {best:.2f}$', (best, n / 2 * np.log(2 * np.pi * best ** 2) + S / (2 * best ** 2)),
                 xytext=(best + 0.25, 3), fontsize=8, arrowprops=dict(arrowstyle='->', color='0.3'))
    plt.ylim(-5, 40)
    plt.xlabel(r'$\sigma$')
    plt.ylabel('contribution to $-\\ln L$')
    plt.legend(fontsize=8, loc='upper right')
    lnl = lambda s: n / 2 * np.log(2 * np.pi * s ** 2) + S / (2 * s ** 2)
    print(f'  sigma: S = {S:.4f}, n = {n}, sqrt(S/n) = {best:.4f}, sqrt(S/(n-2)) = {np.sqrt(S / (n - 2)):.4f}; '
          f'-ln L at 0.3, best, 1.5: {lnl(0.3):.2f}, {lnl(best):.2f}, {lnl(1.5):.2f}')
    save('basics_sigma', (6.0, 3.4))


def basics_landscape_1d():
    """Section 2.3: the straight line's one-dimensional landscape. Left, the data with lines of three slopes
    (intercept fixed at its best value); right, the sum of squares against the slope, a parabola, with the three
    slopes marked."""
    x, y = line_data()
    b0, a0 = np.polyfit(x, y, 1)
    _, (ax1, ax2) = plt.subplots(1, 2)
    slopes = [(b0 - 0.15, 'C1', 'shallower'), (b0, 'C0', 'best'), (b0 + 0.15, 'C2', 'steeper')]
    ax1.plot(x, y, 'o', color='k', ms=4)
    xs = np.array([-0.3, 10.3])
    for b, c, name in slopes:
        ax1.plot(xs, a0 + b * xs, color=c, lw=1.6, label=f'slope {b:.2f} ({name})')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.legend(fontsize=7, loc='upper left')
    ax1.set_title('lines with intercept fixed', fontsize=9)
    bs = np.linspace(b0 - 0.25, b0 + 0.25, 201)
    S = ((y[None, :] - a0 - bs[:, None] * x[None, :]) ** 2).sum(1)
    ax2.plot(bs, S, color='k', lw=1.4)
    for b, c, _ in slopes:
        ax2.plot([b], [float(((y - a0 - b * x) ** 2).sum())], 'o', color=c, ms=7)
    ax2.set_xlabel('slope b')
    ax2.set_ylabel('sum of squares S')
    ax2.set_title('sum of squares against slope: a parabola', fontsize=9)
    print(f'  1d: line S at slopes {[round(float(((y - a0 - b * x) ** 2).sum()), 2) for b, _, _ in slopes]}')
    save('basics_landscape_1d', (7.0, 3.2))


def basics_model_slice():
    """Section 2.3: a one-dimensional slice through the kinetic model's landscape (k1 fixed at its best value),
    which is lopsided."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    p, best = result.problem, np.asarray(result.result.best)
    fmin = float(result.result.best_value)
    k2s = np.linspace(0.10, 0.45, 141)
    F = np.array([p.objective([best[0], np.log10(k)]) for k in k2s]) - fmin
    plt.plot(k2s, F, color='k', lw=1.4)
    plt.plot([10 ** best[1]], [0], 'x', color='C3', ms=9, mew=2, label='best fit')
    plt.xlabel('k2  (k1 held at its best value)')
    plt.ylabel('objective above its minimum')
    plt.legend(loc='upper center')
    print(f'  model slice: rise at k2 = 0.10: {F[0]:.1f}, at k2 = 0.45: {F[-1]:.1f}')
    save('basics_model_slice', (5.0, 3.6))


def basics_landscape_line_3d():
    """Section 2.3: the straight line's sum of squares as a 3-D surface over intercept and slope: the bowl, with
    its lowest point marked."""
    x, y = line_data()
    b0, a0 = np.polyfit(x, y, 1)
    A, B = np.meshgrid(np.linspace(a0 - 1.5, a0 + 1.5, 61), np.linspace(b0 - 0.25, b0 + 0.25, 61))
    S = ((y[None, None, :] - A[..., None] - B[..., None] * x[None, None, :]) ** 2).sum(-1)
    smin = float(S.min())
    ax = plt.figure().add_subplot(projection='3d')
    ax.plot_surface(A, B, S, cmap='viridis', alpha=0.8, linewidth=0, antialiased=True, rstride=2, cstride=2)
    ax.scatter([a0], [b0], [smin], color='C3', s=40, depthshade=False)
    ax.set_zlim(0, float(S.max()))
    ax.set_xlabel('intercept a', labelpad=2)
    ax.set_ylabel('slope b', labelpad=2)
    ax.set_zlabel('S', labelpad=2)           # a long label is clipped by the crop; the caption names it
    ax.view_init(elev=28, azim=-60)
    ax.tick_params(labelsize=7)
    save('basics_landscape_line_3d', (5.0, 4.0), crop=True)


def basics_landscape_line():
    """Section 2.3: the sum of squares of the line as a function of intercept and slope."""
    x, y = line_data()
    b0, a0 = np.polyfit(x, y, 1)
    A, B = np.meshgrid(np.linspace(a0 - 1.5, a0 + 1.5, 241), np.linspace(b0 - 0.25, b0 + 0.25, 241))
    S = ((y[None, None, :] - A[..., None] - B[..., None] * x[None, None, :]) ** 2).sum(-1)
    smin = float(S.min())
    cs = plt.contour(A, B, S - smin, levels=[0.5, 1, 2, 4, 8, 16], colors='C0', linewidths=1)
    plt.clabel(cs, fontsize=7, fmt='%g')
    plt.plot([a0], [b0], 'x', color='C3', ms=9, mew=2, label='best fit')
    plt.xlabel('intercept a')
    plt.ylabel('slope b')
    plt.legend(loc='upper right')
    save('basics_landscape_line', (5.0, 3.6))


def basics_landscape_model():
    """Section 2.3: the objective of the first fit's model as a function of k1 and k2."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    p = result.problem
    best = np.asarray(result.result.best)            # log10 k1, log10 k2
    l1 = np.linspace(best[0] - 0.45, best[0] + 0.45, 121)
    l2 = np.linspace(best[1] - 0.45, best[1] + 0.45, 121)
    F = np.empty((l2.size, l1.size))
    for i, v2 in enumerate(l2):
        for j, v1 in enumerate(l1):
            try:
                F[i, j] = p.objective([v1, v2])
            except Exception:
                F[i, j] = np.nan
    fmin = float(result.result.best_value)
    print(f'  model: best k1 = {10**best[0]:.4f}, k2 = {10**best[1]:.4f}, objective {fmin:.4f}')
    K1, K2 = np.meshgrid(10 ** l1, 10 ** l2)
    cs = plt.contour(K1, K2, F - fmin, levels=[2, 8, 32, 128], colors='C0', linewidths=1)
    plt.clabel(cs, fontsize=7, fmt='%g')
    plt.plot([10 ** best[0]], [10 ** best[1]], 'x', color='C3', ms=9, mew=2, label='best fit')
    plt.xlabel('k1')
    plt.ylabel('k2')
    plt.legend(loc='upper left')
    save('basics_landscape_model', (5.0, 3.6))


SINE_T = np.linspace(0, 10, 51)       # section 2.4: y = sin(k t) sampled at 51 times, true k = 2


def sine_data():
    rng = np.random.default_rng(5)
    return SINE_T, np.sin(2.0 * SINE_T) + rng.normal(0, 0.2, SINE_T.size)


def descend(f, k, step=0.002, lo=0.2, hi=4.0):
    """Walk downhill from k in small steps until no step lowers f: the path a simple local search takes."""
    path = [k]
    while True:
        here = f(k)
        nxt = min([k - step, k + step], key=f)
        if not lo <= nxt <= hi or f(nxt) >= here:
            return np.array(path)
        k = nxt
        path.append(k)


def basics_local_minima():
    """Section 2.4: a landscape with several valleys. The sum of squares of y = sin(k t) against k, and the path a
    local search takes downhill from four starting points."""
    t, y = sine_data()

    def S(k):
        return float(((y - np.sin(k * t)) ** 2).sum())
    ks = np.linspace(0.2, 4.0, 1201)
    plt.plot(ks, [S(k) for k in ks], color='k', lw=1.0)
    ends = []
    for k0, c in [(1.05, 'C1'), (1.75, 'C2'), (2.55, 'C4'), (3.6, 'C5')]:
        path = descend(S, k0)
        Sp = [S(k) for k in path]
        plt.plot(path, Sp, color=c, lw=3, alpha=0.8, solid_capstyle='round')
        plt.plot([k0], [Sp[0]], 'o', color=c, ms=7, mfc='white', mew=1.8)
        plt.plot([path[-1]], [Sp[-1]], 'o', color=c, ms=7)
        ends.append((k0, round(float(path[-1]), 3), round(Sp[-1], 1)))
    plt.xlabel('k')
    plt.ylabel('sum of squares S')
    plt.plot([], [], 'o', color='0.4', mfc='white', mew=1.5, label='start')
    plt.plot([], [], 'o', color='0.4', label='where the search stops')
    plt.legend(loc='upper right', fontsize=8)
    print(f'  local minima (start, end, S): {ends}')
    save('basics_local_minima', (6.0, 3.4))


def basics_repeats():
    """Section 2.5: the straight-line experiment repeated 2000 times with fresh noise; the fitted slopes scatter
    about the true slope with the standard deviation the formula predicts."""
    x = LINE_X
    sxx = float(((x - x.mean()) ** 2).sum())
    rng = np.random.default_rng(12)
    slopes = np.array([np.polyfit(x, 1.0 + 0.8 * x + rng.normal(0, 0.6, x.size), 1)[0] for _ in range(2000)])
    se = 0.6 / np.sqrt(sxx)
    plt.hist(slopes, bins=40, density=True, color='C0', alpha=0.6, label='fitted slopes, 2000 repeats')
    bs = np.linspace(slopes.min(), slopes.max(), 300)
    plt.plot(bs, np.exp(-(bs - 0.8) ** 2 / (2 * se ** 2)) / np.sqrt(2 * np.pi * se ** 2), color='k', lw=1.5,
             label=f'normal, standard deviation {se:.3f}')
    plt.axvline(0.8, color='C3', lw=1.2, ls='--', label='true slope 0.8')
    plt.xlabel('fitted slope b')
    plt.ylabel('probability density')
    plt.legend(fontsize=8, loc='upper left')
    xd, yd = line_data()
    b, a = np.polyfit(xd, yd, 1)
    s = float(np.sqrt(((yd - a - b * xd) ** 2).sum() / (xd.size - 2)))
    inside = np.mean(np.abs(slopes - 0.8) <= 1.96 * se)
    print(f'  repeats: mean {slopes.mean():.4f}, sd {slopes.std(ddof=1):.4f}, formula {se:.4f}, '
          f'within 1.96 se of 0.8: {inside:.3f}; our data: b = {b:.4f}, s = {s:.4f}, se = {s / np.sqrt(sxx):.4f}, '
          f'interval {b - 1.96 * s / np.sqrt(sxx):.3f} to {b + 1.96 * s / np.sqrt(sxx):.3f}; sxx = {sxx}')
    save('basics_repeats', (6.0, 3.4))


def basics_capture():
    """Section 6.5: what 95% means. Left: 50 repeated straight-line experiments, each with its 95% interval for the
    slope (sigma known, estimate +/- 1.96 se); about 95% contain the true slope. Right: the interval of the chapter's
    data held fixed, and the slopes of 2000 new experiments; fewer than 95% land in it (on average over experiments
    83%, P(|Z| < 1.96 / sqrt 2))."""
    from statistics import NormalDist
    x = LINE_X
    sxx = float(((x - x.mean()) ** 2).sum())
    se = 0.6 / np.sqrt(sxx)
    rng = np.random.default_rng(31)
    fig, (a1, a2) = plt.subplots(1, 2)
    est = np.array([np.polyfit(x, 1.0 + 0.8 * x + rng.normal(0, 0.6, x.size), 1)[0] for _ in range(2000)])
    cover = np.abs(est - 0.8) <= 1.96 * se
    for k in range(50):
        c = 'C0' if cover[k] else 'C3'
        a1.plot([est[k] - 1.96 * se, est[k] + 1.96 * se], [k, k], color=c, lw=1.4)
        a1.plot(est[k], k, 'o', color=c, ms=2.5)
    a1.axvline(0.8, color='k', ls='--', lw=1)
    a1.set_xlabel('slope')
    a1.set_ylabel('experiment')
    a1.set_title(f'{cover[:50].sum()} of 50 intervals contain the true slope', fontsize=9)
    xd, yd = line_data()
    b = float(np.polyfit(xd, yd, 1)[0])
    lo, hi = b - 1.96 * se, b + 1.96 * se
    new = np.array([np.polyfit(x, 1.0 + 0.8 * x + rng.normal(0, 0.6, x.size), 1)[0] for _ in range(2000)])
    inside = float(np.mean((new >= lo) & (new <= hi)))
    a2.hist(new, bins=40, color='0.7', density=True, label='slopes of 2000 new experiments')
    a2.axvspan(lo, hi, color='C0', alpha=0.2, label='our 95% interval')
    a2.axvline(0.8, color='k', ls='--', lw=1, label='true slope')
    a2.axvline(b, color='C0', lw=1.2)
    a2.set_xlabel('slope')
    a2.set_yticks([])
    a2.set_title(f'{inside:.0%} of new estimates fall in our interval', fontsize=9)
    a2.legend(fontsize=7, loc='upper left')
    nd = NormalDist()
    capture = np.array([nd.cdf((e + 1.96 * se - 0.8) / se) - nd.cdf((e - 1.96 * se - 0.8) / se) for e in est])
    print(f'  capture: coverage of 2000 intervals {cover.mean():.3f}; our b {b:.4f}, interval {lo:.3f} to {hi:.3f}, '
          f'new estimates inside {inside:.3f} (exact {nd.cdf((hi - 0.8) / se) - nd.cdf((lo - 0.8) / se):.3f}); '
          f'average over experiments {capture.mean():.3f}, range {capture.min():.2f} to {capture.max():.3f}; '
          f'theory {2 * nd.cdf(1.96 / np.sqrt(2)) - 1:.3f}')
    save('basics_capture', (9.0, 3.6))


def basics_band():
    """Section 2.6: the straight line with its 95% confidence band and 95% prediction interval, and 10000 repeats
    of the experiment that check how often each holds what it should."""
    from scipy.stats import t as student
    x, y = line_data()
    n = x.size
    xbar, sxx = x.mean(), float(((x - x.mean()) ** 2).sum())
    q = float(student.ppf(0.975, n - 2))           # t with n - 2 degrees of freedom: 2.262 for 11 points
    xs = np.linspace(0, 10, 201)

    def band(xd, yd, xs, mult):
        b, a = np.polyfit(xd, yd, 1)
        s = float(np.sqrt(((yd - a - b * xd) ** 2).sum() / (n - 2)))
        fit = a + b * xs
        se = s * np.sqrt(1 / n + (xs - xbar) ** 2 / sxx)        # standard error of the line at each x
        pe = s * np.sqrt(1 + 1 / n + (xs - xbar) ** 2 / sxx)    # ... of a new measurement there
        return a, b, s, fit, mult * se, mult * pe

    a, b, s, fit, half, phalf = band(x, y, xs, q)
    plt.fill_between(xs, fit - phalf, fit + phalf, color='C0', alpha=0.12, lw=0, label='95% prediction interval')
    plt.fill_between(xs, fit - half, fit + half, color='C0', alpha=0.35, lw=0, label='95% confidence band')
    plt.plot(xs, fit, color='C0', lw=1.6, label='fitted line')
    plt.plot(xs, 1 + 0.8 * xs, color='0.4', lw=1, ls='--', label='true line')
    plt.plot(x, y, 'o', color='k', ms=5, label='data')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend(fontsize=8, loc='upper left')
    at = {xv: int(round(xv / 10 * 200)) for xv in (0.0, 5.0, 10.0)}
    print(f'  band: t = {q:.4f}, s = {s:.4f}, sxx = {sxx}; ' + ', '.join(
        f'x = {xv:g}: line {fit[i]:.3f} +/- {half[i]:.3f} ({fit[i] - half[i]:.2f} to {fit[i] + half[i]:.2f}), '
        f'new measurement +/- {phalf[i]:.3f}' for xv, i in at.items()))

    # repeat the experiment: how often does each band hold the true line, or a new measurement?
    rng = np.random.default_rng(12)
    true = 1 + 0.8 * xs
    hit = {'t5': 0, 'z5': 0, 't0': 0, 'whole': 0, 'new5': 0}
    for _ in range(10000):
        yd = 1 + 0.8 * x + rng.normal(0, 0.6, n)
        _, _, _, f, ht, pt = band(x, yd, xs, q)
        _, _, _, _, hz, _ = band(x, yd, xs, 1.959964)
        i5, i0 = at[5.0], at[0.0]
        hit['t5'] += abs(f[i5] - true[i5]) <= ht[i5]
        hit['z5'] += abs(f[i5] - true[i5]) <= hz[i5]
        hit['t0'] += abs(f[i0] - true[i0]) <= ht[i0]
        hit['whole'] += bool(np.all(np.abs(f - true) <= ht))
        hit['new5'] += abs(f[i5] - (true[i5] + rng.normal(0, 0.6))) <= pt[i5]
    print('  band repeats: ' + ', '.join(f'{k} {v / 10000:.3f}' for k, v in hit.items()))
    save('basics_band', (6.0, 3.6))


def basics_bootstrap():
    """Section 2.7: the three kinds of bootstrap on the straight line, done by hand as the library does them. Left:
    the data and one replicate data set of each kind, with their fitted lines. Right: the slopes of 1000 replicates
    of each kind, with their 95% percentile intervals."""
    x, y = line_data()
    n = x.size
    b, a = np.polyfit(x, y, 1)
    fit = a + b * x
    res = y - fit
    s = float(np.sqrt((res ** 2).sum() / (n - 2)))
    rng = np.random.default_rng(7)
    B = 1000
    # residuals, standardized (one sigma here), centred and scaled for the 2 fitted parameters
    pool = (res / s - (res / s).mean()) * np.sqrt(n / (n - 2))

    def parametric():
        return fit + s * rng.standard_normal(n), None

    def residual():
        return fit + s * rng.choice(pool, n), None

    def resampled():
        idx = rng.integers(0, n, n)
        return y[idx], idx

    kinds = [('parametric', parametric, 'C0'), ('residuals', residual, 'C2'), ('resampled', resampled, 'C3')]
    print(f'  bootstrap: a = {a:.4f}, b = {b:.4f}, s = {s:.4f}; fit {np.round(fit, 2).tolist()}')
    print(f'  residuals {np.round(res, 2).tolist()}; standardized pool {np.round(pool, 2).tolist()}; '
          f'scale sqrt(n/(n-2)) = {np.sqrt(n / (n - 2)):.4f}')
    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.plot(x, y, 'o', color='k', ms=5, label='data', zorder=3)
    ax1.plot(x, fit, color='k', lw=1.2, label='fitted line')
    slopes = {}
    for name, make, col in kinds:
        # one replicate shown and printed
        yy, idx = make()
        xx = x if idx is None else x[idx]
        bb, aa = np.polyfit(xx, yy, 1)
        print(f'  one {name} replicate: x {xx.astype(int).tolist()}, y {np.round(yy, 2).tolist()}; slope {bb:.4f}')
        if idx is None:
            ax1.plot(xx, yy, 'o', mfc='none', color=col, ms=6, label=f'a {name} data set')
            ax1.plot(x, aa + bb * x, color=col, lw=1, ls='--')
        sl = []
        for _ in range(B):
            yy, idx = make()
            xx = x if idx is None else x[idx]
            if np.ptp(xx) == 0:
                continue                                # all eleven draws at one x: no slope
            sl.append(np.polyfit(xx, yy, 1)[0])
        sl = np.sort(np.array(sl))
        slopes[name] = sl
        lo, hi = np.quantile(sl, [0.025, 0.975])
        print(f'  {name}: {sl.size} replicates, slope median {np.median(sl):.4f}, sd {sl.std(ddof=1):.4f}, '
              f'95% interval {lo:.3f} to {hi:.3f}')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.legend(fontsize=7, loc='upper left')
    bins = np.linspace(min(v.min() for v in slopes.values()), max(v.max() for v in slopes.values()), 40)
    for name, _, col in kinds:
        ax2.hist(slopes[name], bins=bins, histtype='step', color=col, lw=1.4, label=name)
        lo, hi = np.quantile(slopes[name], [0.025, 0.975])
        for v in (lo, hi):
            ax2.axvline(v, color=col, lw=0.8, ls=':')
    ax2.axvline(b, color='k', lw=1, label=f'fitted slope {b:.2f}')
    ax2.set_xlabel('slope b of each replicate')
    ax2.set_ylabel('replicates')
    ax2.legend(fontsize=7, loc='upper left')
    sxx = float(((x - x.mean()) ** 2).sum())
    print(f'  for comparison: t interval {b - 2.2622 * s / np.sqrt(sxx):.3f} to {b + 2.2622 * s / np.sqrt(sxx):.3f}')
    save('basics_bootstrap', (8.0, 3.4))


def basics_overfit():
    """Section 2.6: the straight line against a polynomial of degree 7 on the same eleven points."""
    x, y = line_data()
    n = x.size
    xs = np.linspace(0, 10, 400)
    out = []
    for d, c, name in [(1, 'C0', 'straight line'), (7, 'C3', 'polynomial of degree 7')]:
        coef = np.polyfit(x, y, d)
        S = float(((y - np.polyval(coef, x)) ** 2).sum())
        k = d + 2                                   # the coefficients and the estimated error
        m2lnL = n * np.log(S / n) + n * (1 + np.log(2 * np.pi))    # -2 ln L at the maximum-likelihood error
        aic = m2lnL + 2 * k
        aicc = aic + 2 * k * (k + 1) / (n - k - 1)
        bic = m2lnL + k * np.log(n)
        out.append((d, round(S, 2), round(aic, 1), round(aicc, 1), round(bic, 1)))
        plt.plot(xs, np.polyval(coef, xs), color=c, lw=1.6, label=f'{name}: S = {S:.2f}')
    plt.plot(xs, 1 + 0.8 * xs, color='0.5', lw=1, ls='--', label='true line')
    plt.plot(x, y, 'o', color='k', ms=5, label='data')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend(fontsize=8, loc='upper left')
    print(f'  overfit (degree, S, AIC, AICc, BIC): {out}')
    save('basics_overfit', (6.0, 3.4))


def boehm(path):
    """Sections 4.7.1 and 4.7.2: profiles and bootstrap of the Boehm problem."""
    p = fit.Problem.from_petab(path)
    r = p.fit(n_starts=20)
    pr = p.profile(r.best)
    pr.plot()
    save('profiles', (7.5, 6.5))
    b = p.bootstrap(r.best)
    b.plot()
    save('bootstrap', (7.5, 6.5))


# ---------------------------------------------------------------- bifurcation analysis (part III)

SWITCH = """
    J0: -> x; k0 + k1*x^4/(K^4 + x^4)
    J1: x -> ; k2*x
    k0 = 0.1; k1 = 2; K = 1; k2 = 1; x = 0.1
"""
BRUSSELATOR = """
    J0: -> X; A
    J1: X -> Y; B*X
    J2: 2X + Y -> 3X; X^2*Y
    J3: X -> ; X
    A = 1; B = 1.2; X = 1; Y = 1.2
"""


def bif_rate_balance():
    """Bifurcation concepts: synthesis and degradation of the switch, the steady states where they cross."""
    from scipy.optimize import brentq
    x = np.linspace(0, 7.5, 600)
    syn = lambda x: 0.1 + 2 * x**4 / (1 + x**4)          # noqa: E731
    dsyn = lambda x: 8 * x**3 / (1 + x**4)**2              # noqa: E731
    plt.plot(x, syn(x), color='black', label='synthesis')
    for k2, col in ((0.3, 'C0'), (0.8, 'C1'), (1.6, 'C2')):
        plt.plot(x, k2 * x, color=col, label=f'degradation, k2 = {k2}')
        g = lambda x: syn(x) - k2 * x                      # noqa: E731
        grid = np.linspace(1e-6, 8, 4000)
        for a, b in zip(grid[:-1], grid[1:]):
            if g(a) * g(b) < 0:
                s = brentq(g, a, b)
                stable = dsyn(s) - k2 < 0
                plt.plot(s, syn(s), 'o', color=col, markersize=7, markerfacecolor=col if stable else 'white')
    plt.xlim(0, 7.5)
    plt.ylim(0, 2.4)
    plt.xlabel('x')
    plt.ylabel('rate')
    plt.legend(loc='lower right', fontsize=8)
    save('bif_rate_balance')


def bif_switch():
    """Bifurcation concepts: the switch's diagram in k2, and two simulations in its bistable range."""
    from roadrunner_nitro import bifurcation
    fig, (a1, a2) = plt.subplots(1, 2)
    d = bifurcation.diagram(SWITCH, 'k2', (0.2, 3))
    lo, hi = sorted(b.value for b in d['Fold'])
    a1.axvspan(lo, hi, color='0.92')
    d.plot('x', ax=a1)
    a1.axvline(0.8, color='0.5', linewidth=0.8, linestyle=':')
    a1.set_ylim(0, 3.5)
    a1.set_title('steady states', fontsize=10)
    r = rn.RoadRunner(rn.antimony_to_sbml(SWITCH))
    r.k2 = 0.8
    for x0 in (0.6, 1.0):
        r.resetAll()
        r.x = x0
        res = r.simulate(0, 15, 301, ['time', 'x'])
        a2.plot(res[:, 0], res[:, 1], label=f'x = {x0} at the start')
    a2.set_xlabel('time')
    a2.set_ylabel('x')
    a2.set_ylim(0, 3.5)
    a2.set_title('k2 = 0.8', fontsize=10)
    a2.legend(fontsize=8)
    save('bif_switch', (6.2, 3.0))


def bif_continuation():
    """Bifurcation concepts: the points continuation computes, round the two folds."""
    from roadrunner_nitro import bifurcation
    d = bifurcation.diagram(SWITCH, 'k2', (0.2, 3), max_step=0.15)
    for b in d.branches:
        plt.plot(b.values, b['x'], 'o', color='C0', markersize=3)
        plt.plot(b.values, b['x'], color='C0', linewidth=0.6)
    for b in d['Fold']:
        plt.plot(b.value, b.state['x'], 'o', color='black', markersize=6)
        plt.annotate('LP', (b.value, b.state['x']), textcoords='offset points', xytext=(-16, -4), fontsize=8)
    plt.xlim(0.2, 3)
    plt.ylim(0, 3.5)
    plt.xlabel('k2')
    plt.ylabel('x')
    save('bif_continuation', (5.0, 3.0))


def bif_hopf():
    """Bifurcation concepts: the Brusselator before and after its Hopf point, and its diagram with the orbits."""
    from roadrunner_nitro import bifurcation
    fig, (a1, a2) = plt.subplots(1, 2)
    r = rn.RoadRunner(rn.antimony_to_sbml(BRUSSELATOR))
    for B, col in ((1.5, 'C0'), (2.5, 'C1')):
        r.resetAll()
        r.B = B
        res = r.simulate(0, 40, 801, ['time', 'X'])
        a1.plot(res[:, 0], res[:, 1], color=col, label=f'B = {B}')
    a1.set_xlabel('time')
    a1.set_ylabel('X')
    a1.set_ylim(0, 3.3)
    a1.legend(fontsize=8, loc='upper center', ncol=2)
    a1.set_title('time courses', fontsize=10)
    steady = bifurcation.diagram(BRUSSELATOR, 'B', (1, 4))
    orbits = bifurcation.cycles(BRUSSELATOR, 'B', (1, 4), max_step=0.5)
    steady.plot('X', ax=a2)
    orbits.plot('X', ax=a2)
    a2.set_title('steady state and orbits', fontsize=10)
    save('bif_hopf', (6.2, 3.0))


def bif_cusp():
    """Bifurcation concepts: the folds of the switch followed in two parameters, meeting at a cusp."""
    from roadrunner_nitro import bifurcation
    c = bifurcation.curve(SWITCH, ('k2', 'k0'), (0.2, 3), kind='fold')
    ax = c.plot()
    ax.set_xlim(0.2, 3)
    ax.set_ylim(0, 1.3)
    ax.text(1.04, 0.24, 'bistable', fontsize=8, ha='center')
    ax.text(2.5, 0.35, 'one steady state', fontsize=8, ha='center')
    ax.text(0.6, 0.8, 'one steady state', fontsize=8, ha='center')
    ax.axhline(0.1, color='0.5', linewidth=0.8, linestyle=':')
    save('bif_cusp', (5.0, 3.0))


LOGISTIC = """
    J0: -> x; r*x - x^2
    r = -0.5; x = 0
"""
LAB2 = """
    J0: -> x; r*x*(1 - x) - x*y/(x + a)
    J1: -> y; -c*y + x*y/(x + a) - d*y^2/(y^2 + b^2)
    r = 2; a = 0.6; b = 0.25; c = 0.25; d = 0.1; x = 1.2; y = 1
"""
MORRIS_LECAR = """
    minf := (1 + tanh((v + 0.01)/0.15))/2
    winf := (1 + tanh((v - z)/0.145))/2
    tauw := cosh((v - 0.1)/0.29)
    J0: -> v; y - 0.5*(v + 0.5) - 2*w*(v + 0.7) - minf*(v - 1)
    J1: -> w; 1.15*(winf - w)*tauw
    y = 0.11047; z = 0.1; v = 0.047222; w = 0.32564
"""
CATALYTIC = """
    J0: -> x; 2*q1*z^2 - 2*q5*x^2 - q3*x*y
    J1: -> y; q2*z - q6*y - q3*x*y
    J2: -> s; q4*z - k*q4*s
    z := 1 - x - y - s
    q1 = 2.5; q2 = 2.204678; q3 = 10; q4 = 0.0675; q5 = 1; q6 = 0.1; k = 0.4
    x = 0.001137; y = 0.891483; s = 0.062345
"""
PP2 = """
    J0: -> fish;   p2*fish*(1 - fish) - fish*sharks - p1*(1 - exp(-p3*fish))
    J1: -> sharks; -sharks + p4*fish*sharks
    p1 = 0; p2 = 3; p3 = 5; p4 = 3; fish = 0; sharks = 0
"""


def bif_logistic():
    """Bifurcation, one parameter: branch switching at the branch point of dx/dt = r x - x^2."""
    from roadrunner_nitro import bifurcation
    d = bifurcation.diagram(LOGISTIC, 'r', (-1, 1), switch=True)
    ax = d.plot('x')
    ax.set_ylim(-1, 1)
    save('bif_logistic', (5.0, 3.0))


def bif_lab2():
    """Bifurcation, one parameter: the predator-prey model, started from its coexistence state."""
    from roadrunner_nitro import bifurcation
    r = rn.RoadRunner(rn.antimony_to_sbml(LAB2))
    r.simulate(0, 500, 2)
    d = bifurcation.diagram(r, 'd', (-1, 1))
    ax = d.plot(['x', 'y'])
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.1, 1.6)
    save('bif_lab2', (5.5, 3.2))


def bif_hopf_curve():
    """Bifurcation, two parameters: the Brusselator's Hopf curve in (B, A)."""
    from roadrunner_nitro import bifurcation
    hc = bifurcation.curve(BRUSSELATOR, ('B', 'A'), (1, 4), kind='hopf', max_points=60)
    ax = hc.plot()
    ax.text(3.2, 0.6, 'oscillates', fontsize=8, ha='center')
    ax.text(1.6, 1.4, 'stable steady state', fontsize=8, ha='center')
    ax.set_xlim(1, 4)
    ax.set_ylim(0, 1.8)
    save('bif_hopf_curve', (5.0, 3.0))


def bif_morris_lecar():
    """Bifurcation, periodic orbits: Morris-Lecar's subcritical Hopf point and fold of cycles."""
    from roadrunner_nitro import bifurcation
    rest = bifurcation.diagram(MORRIS_LECAR, 'y', (-0.1, 0.15), max_step=0.01)
    spikes = bifurcation.cycles(MORRIS_LECAR, 'y', (-0.1, 0.15), intervals=30)
    fig, (a1, a2) = plt.subplots(1, 2)
    rest.plot('v', ax=a1)
    spikes.plot('v', ax=a1)
    a1.set_title('y from -0.1 to 0.15', fontsize=10)
    rest.plot('v', ax=a2)
    spikes.plot('v', ax=a2)
    a2.set_xlim(0.06, 0.1)
    a2.set_ylim(-0.4, 0.5)
    a2.set_title('near the Hopf point', fontsize=10)
    save('bif_morris_lecar', (6.2, 3.0))


def bif_catalytic():
    """Bifurcation, two parameters: the catalytic oscillator's fold and Hopf curves."""
    from roadrunner_nitro import bifurcation
    folds = bifurcation.curve(CATALYTIC, ('q2', 'k'), (0.8, 2.3), kind='fold', max_step=0.025, max_points=300)
    hopfs = bifurcation.curve(CATALYTIC, ('q2', 'k'), (0.8, 2.3), kind='hopf', max_step=0.1, max_points=400)
    ax = folds.plot(label='folds')
    hopfs.plot(ax=ax, color='C1', label='Hopf points')
    ax.set_xlim(0.8, 1.8)
    ax.set_ylim(0, 2)
    save('bif_catalytic', (5.5, 3.4))


def bif_lpc():
    """Bifurcation, two parameters: Morris-Lecar's fold of cycles followed in (y, z)."""
    from roadrunner_nitro import bifurcation
    hopf = bifurcation.curve(MORRIS_LECAR, ('y', 'z'), (0.02, 0.2), kind='hopf', max_step=0.005)
    ax = hopf.plot(color='C1', label='Hopf points', labels=False)
    for direction, n in (('up', 150), ('down', 60)):
        lpc = bifurcation.cycle_curve(MORRIS_LECAR, ('y', 'z'), (-0.1, 0.2), kind='lpc', intervals=30,
                                      max_points=n, direction=direction)
        print(direction, lpc.branches)
        lpc.plot(ax=ax, color='C0', label='folds of cycles' if direction == 'up' else None, labels=False)
    for b in hopf['GH']:
        ax.plot(b.value, b.value2, 'o', color='red', markersize=5)
        ax.annotate('GH', (b.value, b.value2), textcoords='offset points', xytext=(4, 4), fontsize=8)
    ax.plot(0.0757, 0.1, 'o', color='black', markersize=4)
    ax.plot(0.0846, 0.1, 'o', color='black', markersize=4)
    ax.axhline(0.1, color='0.5', linewidth=0.8, linestyle=':')
    ax.set_xlim(0.02, 0.2)
    ax.set_ylim(0.06, 0.125)
    save('bif_lpc', (5.0, 3.2))


def bif_pp2():
    """Bifurcation, automatic diagram: AUTO's predator-prey model PP2."""
    from roadrunner_nitro import bifurcation
    x = bifurcation.explore(PP2, 'p1', (0, 1), cycles=True, max_step=0.02)
    ax = x.plot('fish')
    ax.set_ylim(-0.1, 1.1)
    save('bif_pp2', (5.5, 3.4))


# ---------------------------------------------------------------- frequency response (Bode plots)

LAG = """
    J0: $X -> S1; k0*X
    J1: S1 -> ; k1*S1
    X = 2; k0 = 0.5; k1 = 0.3; S1 = 1
"""
SPRING = """
    R1: -> x1; u - 2*z*wn*x1 - wn^2*x2
    R2: -> x2; x1
    u = 1; z = 0.1; wn = 2; x1 = 0; x2 = 0
"""
PATHWAY = """
    J1: $X0 -> S1; k1*X0
    J2: S1 -> S2;  k2*S1
    J3: S2 -> ;    k3*S2
    X0 = 10; S1 = 0; S2 = 0; k1 = 0.5; k2 = 0.3; k3 = 0.1
"""


def bode_driven():
    """Frequency response: the lag driven by a sinusoidal k0, input and output after the transient."""
    w, a = 0.6, 0.05
    r = rn.RoadRunner(rn.antimony_to_sbml(LAG.replace('k0 = 0.5;', '') + '\n    k0 := 0.5 + a*sin(w*time)\n'
                                          f'    a = {a}; w = {w}\n'))
    res = r.simulate(0, 200, 8001, ['time', 'S1'])
    t, s1 = res[:, 0], res[:, 1]
    keep = t >= 150
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True)
    a1.plot(t[keep], 0.5 + a * np.sin(w * t[keep]), color='C0')
    a1.set_ylabel('input k0')
    a2.plot(t[keep], s1[keep], color='C1')
    a2.set_ylabel('output S1')
    a2.set_xlabel('time')
    late = s1[keep]
    print('S1 amplitude', (late.max() - late.min()) / 2, 'mean', (late.max() + late.min()) / 2)
    # the lag: from a peak of the input to the next peak of the output
    tk = t[keep]
    ip = tk[np.argmax(0.5 + a * np.sin(w * tk[tk < 150 + 2 * np.pi / w]))]
    later = tk > ip
    op = tk[later][np.argmax(s1[keep][later][tk[later] < ip + 2 * np.pi / w])]
    print('input peak', ip, 'output peak', op, 'lag', op - ip)
    for ax in (a1, a2):
        ax.axvline(ip, color='0.5', linewidth=0.8, linestyle=':')
        ax.axvline(op, color='0.5', linewidth=0.8, linestyle=':')
    save('bode_driven', (5.5, 3.6))


def bode_lag():
    """Frequency response: the Bode plot of the first-order lag, with its corner frequency marked."""
    r = rn.RoadRunner(rn.antimony_to_sbml(LAG))
    b = r.bode('k0', 'S1')
    gain, ph = b.plot(title='')
    for ax in (gain, ph):
        ax.axvline(0.3, color='0.5', linewidth=0.8, linestyle=':')
    save('bode_lag', (5.5, 4.4))


def bode_pathway():
    """Frequency response: the two-step pathway of chapter 4, input k1, outputs S1 and S2."""
    r = rn.RoadRunner(rn.antimony_to_sbml(PATHWAY))
    b = r.bode('k1', ['S1', 'S2'])
    b.plot(title='')
    save('bode_pathway', (5.5, 4.4))


def bode_spring():
    """Frequency response: resonance of the damped oscillator for three damping ratios."""
    r = rn.RoadRunner(rn.antimony_to_sbml(SPRING))
    axes = None
    for z in (0.05, 0.2, 0.7):
        r.setValue('z', z)
        b = r.bode('u', 'x2', fmin=0.02, fmax=200, points=400)
        if axes is None:
            _, axes = plt.subplots(2, 1, sharex=True)
        axes[0].semilogx(b.frequency, b.magnitude_db_of('x2'), label=rf'$\zeta$ = {z}')
        axes[1].semilogx(b.frequency, b.phase_of('x2'), label=rf'$\zeta$ = {z}')
    axes[0].set_ylabel('gain (dB)')
    axes[1].set_ylabel('phase (degrees)')
    axes[1].set_xlabel('frequency (rad / time)')
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(True, which='both', alpha=0.3)
    save('bode_spring', (5.5, 4.4))


def bode_rates():
    """Frequency response: reaction rates as outputs of the lag."""
    r = rn.RoadRunner(rn.antimony_to_sbml(LAG))
    b = r.bode('k0', ['S1', 'J1', 'J0'])
    b.plot(title='')
    save('bode_rates', (5.5, 4.4))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'bode':
        for name in sys.argv[2:]:
            globals()['bode_' + name]()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'bode':
        for f in (bode_driven, bode_lag, bode_pathway, bode_spring, bode_rates):
            f()
        sys.exit()
    if len(sys.argv) > 2 and sys.argv[1] == 'basics':
        for name in sys.argv[2:]:
            globals()['basics_' + name]()
        sys.exit()
    if len(sys.argv) > 2 and sys.argv[1] == 'bif':
        for name in sys.argv[2:]:
            globals()['bif_' + name]()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'bif':
        for f in (bif_rate_balance, bif_switch, bif_continuation, bif_hopf, bif_cusp, bif_logistic, bif_lab2,
                  bif_hopf_curve, bif_morris_lecar, bif_catalytic, bif_lpc, bif_pp2):
            f()
        sys.exit()
    basics_normal()
    basics_line()
    basics_sigma()
    basics_landscape_1d()
    basics_model_slice()
    basics_landscape_line_3d()
    basics_landscape_line()
    basics_landscape_model()
    basics_local_minima()
    basics_repeats()
    basics_capture()
    basics_band()
    basics_bootstrap()
    basics_overfit()
    time_course()
    first_fit()
    residuals()
    bands()
    two_species()
    damped_cosine()
    against_x()
    compare_models()
    if len(sys.argv) > 1:
        boehm(sys.argv[1])
    else:
        print('profiles.pdf, bootstrap.pdf skipped: give the path of the Boehm problem.yaml')
