import numpy as np
from multiprocessing import Pool
import unittest
import pandas as pd
import sys
import pickle
import os
import copy

# roadrunner_nitro: upstream wraps this whole file in try/except, so without ray none of it ran and nothing said so.
# Only the ray test needs it.
try:
    import ray
except ImportError:
    ray = None

print(f"Python interpreter at: {sys.executable}")

# sys.path += [
#     # r'/mnt/d/roadrunner/roadrunner/cmake-build-release-wsl/lib/site-packages'
#     # r"D:\roadrunner\roadrunner\install-msvc2019-rel\site-packages",
#     # r"D:\roadrunner\roadrunner\cmake-build-release-visual-studio\lib\site-packages"
#
# ]
import roadrunner
# from roadrunner import *

import roadrunner.tests.TestModelFactory as tmf
from roadrunner.roadrunner import RoadRunner


from pickle_workers import simulate_return_None, simulate_return_NamedArray, simulate_return_dataframe


class RoadRunnerPickleTests(unittest.TestCase):
    def setUp(self):
        rr = RoadRunner(tmf.SimpleFlux().str())
        rr.setIntegrator("gillespie")
        gillespie = rr.getIntegrator()
        gillespie.seed = 123
        self.rr = rr

    def tearDown(self):
        pass

    # @unittest.skip("Takes too long to run when running all CTest. Not sure why...")
    def test_to_pickle_and_back(self):
        pfile = os.path.join(os.path.dirname(__file__), "pkl.serialization")
        with open(pfile, 'wb') as f:
            pickle.dump(self.rr, f)

        self.assertTrue(os.path.isfile(pfile))

        with open(pfile, "rb") as f:
            rr = pickle.load(f)
        try:
            data = rr.simulate(0, 10, 11)
        except Exception:
            self.fail("Cannot simulate a serialization loaded model")

        self.assertEqual(data.shape, (11, 3))

        if os.path.isfile(pfile):
            os.remove(pfile)

    # @unittest.skip("Takes too long to run when running all CTest. Not sure why...")
    def test_we_can_copy_rr(self):
        rr2 = copy.copy(self.rr)
        self.assertNotEqual(hex(id(self.rr)), hex(id(rr2)))

    # roadrunner_nitro: was skipped upstream (the pool hung CTest)
    def test_pool_returns_None(self):
        p = Pool(processes=4)
        p.map(simulate_return_None, [self.rr for i in range(10)])
        p.close()

    # roadrunner_nitro: was skipped upstream (the pool hung CTest)
    def test_pool_returns_DataFrame(self):
        N = 10
        p = Pool(processes=4)
        dfs = p.map(simulate_return_dataframe, [self.rr for i in range(N)])
        p.close()
        self.assertEqual(len(dfs), 10)
        dct = {i: df for i, df in enumerate(dfs)}
        df = pd.concat(dct, axis=0)
        print(df)
        self.assertEqual(df.shape, (N * 11, 3))

    # roadrunner_nitro: was skipped upstream (the pool hung CTest)
    def test_pool_returns_NamedArray(self):
        N = 10
        p = Pool(processes=4)
        arrs = p.map(simulate_return_NamedArray, [self.rr for i in range(N)])
        p.close()
        print(arrs)
        data = np.vstack(arrs)
        self.assertEqual((110, 3), data.shape)

    @unittest.skipIf(ray is None, "ray is not installed")  # roadrunner_nitro: was always skipped upstream
    def test_using_ray_library(self):
        import roadrunner

        # defined here, so that ray sends the class itself and its workers need not import this file
        class SimulatorActorPath(object):
            """Ray actor to execute simulations."""

            def __init__(self, r: roadrunner.RoadRunner):
                self.r: roadrunner.RoadRunner = r

            def simulate(self, size=1):
                num_points = 101
                results = np.ndarray((size, num_points, 3))  # time, S1, S2 (roadrunner_nitro: was 2)
                for k in range(size):
                    self.r.resetAll()
                    results[k] = self.r.simulate(0, 100, num_points)
                return results

        ray.init(ignore_reinit_error=True)
        self.addCleanup(ray.shutdown)

        actor_count = 10  # cores to run this on

        rr = roadrunner.RoadRunner(tmf.SimpleFlux().str())
        simulators = [ray.remote(SimulatorActorPath).remote(rr) for _ in range(actor_count)]

        # run simulations
        sim_per_actor = 10
        tc_ids = []
        for k, simulator in enumerate(simulators):
            tcs_id = simulator.simulate.remote(size=sim_per_actor)
            tc_ids.append(tcs_id)
        results = ray.get(tc_ids)
        data = np.vstack(results)
        self.assertEqual((100, 101, 3), data.shape)

if __name__ == "__main__":
    unittest.main()
