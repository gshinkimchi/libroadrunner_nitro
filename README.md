# libroadrunner_nitro

An extended version of [libroadrunner](https://github.com/sys-bio/roadrunner) for simulating biochemical models
(SBML), written in Rust. It keeps libroadrunner's programming interfaces and gives the same results, and adds model
fitting: estimating parameters from data (PEtab problems, or a model and a data table), with exact gradients and
uncertainty analysis, and bifurcation analysis: how steady states and their stability change with a parameter.
libroadrunner remains the workhorse for simulation; use this
one where you need the extensions. It needs neither libroadrunner nor libsbml, so the two can be installed side by
side.

Documentation: **https://hsauro.github.io/libroadrunner_nitro/**, with
[model fitting in Python](https://hsauro.github.io/libroadrunner_nitro/python/) and
[bifurcation analysis in Python](https://hsauro.github.io/libroadrunner_nitro/python/bifurcation.html) (recipes and
the API reference) and the [C API reference](https://hsauro.github.io/libroadrunner_nitro/capi/) (libroadrunner's C
API, the parameter-estimation API and the bifurcation API); a user manual is in preparation.

You can use it two ways:

| If you write... | Use | Section |
|---|---|---|
| Python | the Python package `roadrunner_nitro` | [Use it from Python](#use-it-from-python) |
| C, C++, MATLAB, Julia, C#, R, or anything that can load a C library | the C library `libroadrunner_nitro_c_api`, which has all 350 functions of libroadrunner's C API | [Use it from C and other languages](#use-it-from-c-and-other-languages-the-c-library) |

It is the engine inside [Tellurium Nitro](https://github.com/gshinkimchi/tellurium-nitro). If you want the full
tellurium experience in Python (`te.loada(...)`, plotting, SED-ML, COMBINE archives), install Tellurium Nitro
instead; it includes this engine.

Your existing `libroadrunner` is not touched: this package has its own name (`roadrunner_nitro`), so both can be
installed side by side.

Tested on every change on Windows (x64), macOS (Apple Silicon) and Linux (x86_64), with Python 3.10 to 3.13;
a ready-built package also exists for Linux (ARM64). On an Intel Mac, pip builds it from source (it needs Rust).

## Quick install (Python)

```bash
pip install roadrunner-nitro
```

This installs a ready-built package (`import roadrunner_nitro`); no Rust or compiler is needed. It becomes
available with the 1.0.0 release on PyPI; until then, build it from source with the steps below. The C library
is built from source only.

---

## Step 1: Install the tools (once)

Open a terminal (macOS: the Terminal app; Windows: PowerShell) and check each of these:

1. **git**: `git --version`. If missing: on macOS run `xcode-select --install`; on Windows get it from
   https://git-scm.com.
2. **Python 3.10 or newer** (only needed for the Python package): `python3 --version`. If missing:
   https://python.org.
3. **Rust**, which compiles the engine: `cargo --version`. If missing:
   - macOS / Linux: run `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`, then close and
     reopen the terminal.
   - Windows: download and run `rustup-init.exe` from https://rustup.rs. When it asks to install the
     "Visual Studio C++ Build Tools", say yes.

## Step 2: Download it

```bash
git clone https://github.com/gshinkimchi/libroadrunner_nitro.git
cd libroadrunner_nitro
```

Run all the commands below from inside this `libroadrunner_nitro` folder.

---

## Use it from Python

### Install

Make a fresh virtual environment (a private folder of Python packages, so nothing else on your computer changes)
and install into it. The build takes 1-3 minutes the first time.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install .
```

Check it:

```bash
python -c "import roadrunner_nitro; print('ok')"
```

Each time you open a new terminal, run `source .venv/bin/activate` again before using it.

You can also skip the download and install straight from GitHub (Rust is still needed):
`pip install git+https://github.com/gshinkimchi/libroadrunner_nitro.git`

### Your first simulation

Save this as `first.py` and run `python first.py`:

```python
import roadrunner_nitro as rn

# Write the model in Antimony (a short text format) and turn it into SBML.
# To use your own SBML file instead: sbml = open('my_model.xml').read()
sbml = rn.antimony_to_sbml('''
    J1: $X0 -> S1; k1*X0     # S1 is made from X0 at rate k1*X0 ($ means X0 is held fixed)
    J2: S1 -> ;    k2*S1     # S1 is broken down at rate k2*S1
    X0 = 10; k1 = 0.5; k2 = 0.2
''')

r = rn.RoadRunner(sbml)

result = r.simulate(0, 10, 6)        # from time 0 to 10, 6 time points
print(r.timeCourseSelections)        # what the columns are: ['time', '[S1]']
print(result)                        # a numpy array, one row per time point

r.steadyState()                      # find where the system settles
print('S1 at steady state:', r['S1'])                  # 25.0
print('control of k1 over J2:', r.getCC('J2', 'k1'))   # 1.0

r['k1'] = 1.0                        # change a parameter
r.reset()                            # put S1 back to its starting amount (k1 stays 1.0)
print(r.simulate(0, 10, 6))
```

The method names are libroadrunner's: `simulate`, `steadyState`, `getCC`, `getValue`, `setValue`, `reset`, and
so on, with the model's own lists on `r.model` (`r.model.getFloatingSpeciesIds()`, `r.model.getReactionRates()`).
Matrices (the Jacobian, the stoichiometry matrix, control coefficients) come back as named arrays with
`rownames` and `colnames`, as in libroadrunner.

### Fit a model to data (parameter estimation, in development)

`roadrunner_nitro.fit` estimates parameters from data: exact gradients, multistart least squares, and confidence
intervals. For one time course it takes three lines:

```python
from roadrunner_nitro import fit

data = {'time': [0, 2, 4, 6, 8, 10, 15, 20, 25, 30],
        'S1':   [0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6]}
r = fit.fit_model(sbml, data, ['k1', 'k2'])    # the model above (Antimony, SBML, a file or a RoadRunner)
print(r)                                            # k1, k2 with 95% intervals
r.plot()                                            # the data and the fitted curve (needs matplotlib)
```

The parameters are searched from 1/1000 to 1000 times their value in the model, on a log scale; the measurement
error is estimated from the scatter of the data unless you give it (`sigma=0.5`). `data` can also be a pandas
table or a `simulate()` result. For several experiments, or a [PEtab](https://petab.readthedocs.io) problem, use
`fit.Problem`:

```python
p = fit.Problem.from_petab('problem.yaml')     # or build it by hand, below

p = fit.Problem(sbml)
p.add_parameter('k1', lower=1e-3, upper=1e3)   # a wide positive range is searched on a log scale
p.add_parameter('k2', lower=1e-3, upper=1e3)
p.add_condition('normal')                      # the model as it is
p.add_condition('half', {'X0': 5})             # an experiment with X0 changed
p.add_observable('S1_obs', 'S1', noise_formula='0.1')
p.add_measurements('normal', 'S1_obs', times, values)   # your data
p.add_measurements('half', 'S1_obs', times, values_half)

r = p.fit(n_starts=20)                         # fits from 20 starting points, on all cores
print(r)                                       # best parameters, and how many starts found them
r = p.fit(global_method='shade')               # or search the whole range first ('pso', 'de', 'shade'),
                                               # then refine its best points
print(p.fisher(r.best))                        # 95% confidence intervals
```

Complete examples: `examples/python/fit_simple.py` (the shortest: two rate constants from one time course),
`examples/python/fit_two_species.py` (two measured species, a missing value, giving the measurement error),
`examples/python/fit_basic.py` (the whole workflow on a small model, with a plot of the fit)
and `examples/python/fit_petab.py problem.yaml` (any PEtab problem, including fitting with scipy's optimizers
driven by the exact gradient). The same fitting is in the C library through `rrc_fit.h` (see
`capi/examples/fit.c`, and `capi/examples/sample.c` for posterior sampling). PEtab placeholders, pre-equilibration and steady-state measurements (time `inf`) are
supported; models with events, priors, and problems too large for forward sensitivities come later and are
refused with a clear error until then.

### Bifurcation analysis

`roadrunner_nitro.bifurcation` follows a model's steady states as one parameter varies, round folds, with the
stability of each, and locates and classifies folds, branch points and Hopf points (supercritical or subcritical).
It also follows folds and Hopf points in two parameters (`curve`), the periodic orbits born at Hopf points
(`cycles`), their bifurcations in two parameters (`cycle_curve`), and builds a whole diagram automatically
(`explore`):

```python
from roadrunner_nitro import bifurcation

d = bifurcation.diagram(sbml, 'k2', (0.1, 2))  # a RoadRunner, SBML, Antimony or a file; from the current steady state
print(d)                                        # the bifurcations found
d.plot('S1')                                    # steady states: solid stable, dashed unstable
```

It runs the numerical methods of [bifurcata](https://github.com/sys-bio/bifurcata-rs) (in `crates/bifurcata`) on
the model's exact Jacobian. The same analysis is in the C library through `rrc_bif.h` (see `capi/examples/bif.c`).

---

## Use it from C and other languages (the C library)

Many programs use libroadrunner through its C library instead of Python: C and C++ programs, MATLAB, Julia, R, C#,
Delphi and others. This repository builds a drop-in replacement, `libroadrunner_nitro_c_api`. It has **all 350
functions** of libroadrunner's C API (`rrc_api.h`, `rrc_types.h`, `rrc_utilities.h`) with the same names,
arguments and memory rules. It does not need Python, libroadrunner or libsbml.

### Build the library

Needs only git and Rust (Step 1). Takes 1-3 minutes.

```bash
cargo build --release -p roadrunner_nitro_c_api
```

This makes one file in the folder `target/release/`:

| System | File |
|---|---|
| macOS | `libroadrunner_nitro_c_api.dylib` |
| Linux | `libroadrunner_nitro_c_api.so` (untested) |
| Windows | `roadrunner_nitro_c_api.dll` (untested) |

The header files you `#include` are in `capi/include/`. They are libroadrunner's own headers, unchanged.

The library is tuned for the processor of the computer that built it. To use it on a different computer, delete
the `.cargo` folder first and build again; that makes a library that runs on any computer of the same type.

**Check it** (optional, needs Python): this confirms the library has every function in the headers.

```bash
python3 capi/tests/check_exports.py       # prints: 457 declared / 457 exported
```

### Use it from C or C++

A complete example is in [`capi/examples/simulate.c`](capi/examples/simulate.c). It loads a model, simulates it,
and finds the steady state and a control coefficient. The core of a program looks like this:

```c
#include <stdio.h>
#include "rrc_api.h"

int main(void) {
    RRHandle rr = createRRInstance();
    if (!loadSBMLFromFile(rr, "model.xml")) {          /* or loadSBML(rr, sbml_text) */
        printf("error: %s\n", getLastError());
        return 1;
    }
    RRCDataPtr result = simulateEx(rr, 0, 10, 100);    /* time 0 to 10, 100 points */
    double value;
    getRRCDataElement(result, 99, 1, &value);          /* last row, column 1 (column 0 is time) */
    printf("%g\n", value);
    freeRRCData(result);                               /* free what the library gives you, as with libroadrunner */
    freeRRInstance(rr);
    return 0;
}
```

Compile and run the example (macOS and Linux):

```bash
cc -I capi/include capi/examples/simulate.c \
   -L target/release -lroadrunner_nitro_c_api -Wl,-rpath,$PWD/target/release -o simulate
./simulate                  # uses the model built into the example
./simulate my_model.xml     # or any SBML file
```

What the flags mean: `-I capi/include` finds the headers; `-L target/release -lroadrunner_nitro_c_api` links the
library; `-Wl,-rpath,...` tells the program where to find the library when it runs. With the built-in model it
prints a time course and then `steady state S1 = 25 (expected 25), control coefficient of J2 on k1 = 1 (expected 1)`.

On Windows (untested), from the "Developer Command Prompt for Visual Studio": compile with
`cl /I capi\include capi\examples\simulate.c target\release\roadrunner_nitro_c_api.dll.lib`, and keep
`roadrunner_nitro_c_api.dll` in the same folder as `simulate.exe`.

### Use it from Python through the C library

Python's built-in `ctypes` can call the C library directly, with no Python package installed:

```python
import ctypes
rr = ctypes.CDLL("target/release/libroadrunner_nitro_c_api.dylib")   # .so on Linux, .dll on Windows
rr.createRRInstance.restype = ctypes.c_void_p
rr.loadSBMLFromFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
rr.simulateEx.restype = ctypes.c_void_p
rr.simulateEx.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int]
rr.getRRDataNumRows.argtypes = [ctypes.c_void_p]
rr.getRRCDataElement.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
rr.freeRRCData.argtypes = [ctypes.c_void_p]
rr.freeRRInstance.argtypes = [ctypes.c_void_p]

h = rr.createRRInstance()
rr.loadSBMLFromFile(h, b"model.xml")
res = rr.simulateEx(h, 0.0, 10.0, 11)
v = ctypes.c_double()
rr.getRRCDataElement(res, rr.getRRDataNumRows(res) - 1, 1, ctypes.byref(v))
print(v.value)
rr.freeRRCData(res)
rr.freeRRInstance(h)
```

### Use it from MATLAB, Julia, C# and others

Load the library file the same way you would load libroadrunner's, with the headers from `capi/include`
(these were not tested here):

- **MATLAB**: `loadlibrary('libroadrunner_nitro_c_api', 'rrc_api.h', 'addheader', 'rrc_types.h')`, then
  `h = calllib('libroadrunner_nitro_c_api', 'createRRInstance')`.
- **Julia**: `h = ccall((:createRRInstance, "libroadrunner_nitro_c_api"), Ptr{Cvoid}, ())`.
- **C#**: `[DllImport("roadrunner_nitro_c_api")] static extern IntPtr createRRInstance();`

### Switch an existing libroadrunner program to this engine

Either rebuild the program with `-lroadrunner_nitro_c_api` instead of `-lroadrunner_c_api`, or, without
rebuilding, give this library libroadrunner's file name and put it where the program looks for libroadrunner.
On macOS:

```bash
cp target/release/libroadrunner_nitro_c_api.dylib /path/to/libroadrunner_c_api.dylib
install_name_tool -id @rpath/libroadrunner_c_api.dylib /path/to/libroadrunner_c_api.dylib
```

The program then runs on this engine unchanged.

### Where it differs from libroadrunner's C API

Only where libroadrunner's behaves wrongly:

| Function | libroadrunner | This library |
|---|---|---|
| `getRatesOfChange` | values in a different order from `getRatesOfChangeIds` | values match the ids |
| `setTimeCourseSelectionList("time, cc(S1, k1)")` | splits inside `cc(...)` at the comma | splits only between selections |
| `loadSimulationSettings` | settings have no effect | start, duration, steps and tolerances are applied |
| `getFloatingSpeciesInitialConcentrationByIndex` | a bad index returns "success" without a value | a bad index is an error |
| `getConfigurationXML`, `writeRRData` | declared but missing | implemented |
| `steadyState` | gives up when Newton's method fails from the current state | also finds steady states Newton alone misses |
| euler / rk4 / rk45 integrators | ignore events after the start time | apply every event |

---

## Troubleshooting

- **`cargo: command not found`**: Rust isn't installed, or the terminal was opened before installing it. Do
  Step 1 again, then open a new terminal.
- **`pip install .` fails**: read the last lines of the error. Usually Rust is missing (above) or Python is
  older than 3.10.
- **`No module named roadrunner_nitro`**: the virtual environment isn't active. Run
  `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`).
- **A C program says `Library not loaded` or `cannot open shared object file`**: it can't find the library
  file. Compile with the `-Wl,-rpath,...` flag shown above, or copy the library file next to the program.

## Tests

- **Rust**: `cargo test --workspace --release` (the engine and the vendored crates).
- **Speed and identical results**: `cargo run --release --example speed -- out.tsv models/` times loading,
  simulation, the Jacobian, the steady state and control coefficients for every model and stores a hash of each
  result's bits; `... speed -- --compare before.tsv after.tsv` lists every result a change to the engine moved.
- **C library**: build it (above), install the Python package (`maturin develop --release`) and `pytest`, then
  run `python -m pytest capi/tests` (30 tests) and `python capi/tests/check_exports.py` (every function the
  headers declare is exported). `capi/tests/smoke.c` is a C program to build and check for leaks by hand (its
  header says how).
- **Python package**: from this repository, `python -m pytest tests`. The tests compare results with stored
  libroadrunner results (`tests/reference/*.npz`) and need `antimony`; the comparisons with a running
  libroadrunner need `libroadrunner==2.11.0` and skip without it. The SBML Test Suite cases skip unless the suite
  is in `tests/models/sbml-test-suite` (or `SBML_SEMANTIC_DIR`): `tests/models/README.md` says how to fetch it.
  `python -m pytest tests/libroadrunner` runs libroadrunner's own tests, ported (collected only when named).
  CI runs all of these.

## Credits

`crates/antimony` and `crates/sbml-io` come from
[sys-bio/PathwayDesigner-rs](https://github.com/sys-bio/PathwayDesigner-rs) (see `crates/UPSTREAM`). The C
headers in `capi/include/` come from [sys-bio/roadrunner](https://github.com/sys-bio/roadrunner) (Apache 2.0,
University of Washington). This repository is the `rrs/` folder of Tellurium Nitro, split out with its history.

## License

Apache License 2.0, see [`LICENSE`](LICENSE). The crates bundled under `crates/` carry their own licences:
`antimony-rs` and `sbml-io` are MIT or Apache-2.0 (your choice), `bifurcata` is MIT.
