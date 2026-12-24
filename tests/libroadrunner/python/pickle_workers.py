"""What the pool workers of test_pickle.py run (roadrunner_nitro: moved out of it, because a worker imports the module
of its function, and test_pickle.py needs the test models that only conftest.py sets up)."""
import pandas as pd


def simulate_return_None(r):
    r.resetAll()
    print(r.simulate(0, 10, 11))


def simulate_return_dataframe(r):
    r.resetAll()
    data = r.simulate(0, 10, 11)
    df = pd.DataFrame(data, columns=data.colnames)
    return df


def simulate_return_NamedArray(r):
    r.resetAll()
    return r.simulate(0, 10, 11)
