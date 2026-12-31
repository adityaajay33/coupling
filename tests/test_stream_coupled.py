import unittest

import numpy as np
import warp as wp

from coupling.benchmarks import build_admm_cloth_attach, build_admm_contacts, run_scene
from coupling.stream_coupled import ConcurrentSpeculativeADMM, DualGraphADMMRunner


class TestStreamCoupled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_concurrent_streams_exact_parity_and_graph_capture(self):
        serial = build_admm_contacts(
            grid_n=16,
            admm_iterations=12,
            solver_cls=ConcurrentSpeculativeADMM,
            solver_kwargs={"draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": False},
        )
        par = build_admm_contacts(
            grid_n=16,
            admm_iterations=12,
            solver_cls=ConcurrentSpeculativeADMM,
            solver_kwargs={"draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True},
        )
        ref = run_scene(serial, steps=30)
        got = run_scene(par, steps=30, ref_positions=ref["positions"])
        self.assertTrue(got["finite"])
        self.assertLess(got["pos_rmse"], 1e-4)

        # Must capture parallel fork-join DAG into a single CUDA Graph without error
        with wp.ScopedCapture() as cap:
            for _ in range(2):
                par.state_0.clear_forces()
                par.solver.step(par.state_0, par.state_1, par.control, par.contacts, par.dt)
                par.state_0, par.state_1 = par.state_1, par.state_0
        wp.capture_launch(cap.graph)
        wp.synchronize()
        self.assertTrue(np.all(np.isfinite(par.state_0.particle_q.numpy())))

    def test_concurrent_streams_cloth_attach_parity(self):
        ref = run_scene(build_admm_cloth_attach(cloth_dim=14, admm_iterations=16), steps=50)
        par = build_admm_cloth_attach(
            cloth_dim=14,
            admm_iterations=6,
            solver_cls=ConcurrentSpeculativeADMM,
            solver_kwargs={"draft_iters": 10, "verify_rounds": 1, "learn_secant": True, "concurrent_streams": True},
        )
        got = run_scene(par, steps=50, ref_positions=ref["positions"])
        self.assertTrue(got["finite"])
        self.assertLess(got["attach_err"], 0.03)
        self.assertLess(got["pos_rmse"], 0.01)

    def test_dual_graph_runner_skips_free_fall_and_activates_on_contact(self):
        sc = build_admm_contacts(
            grid_n=12,
            admm_iterations=12,
            solver_cls=ConcurrentSpeculativeADMM,
            solver_kwargs={"draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True},
        )
        runner = DualGraphADMMRunner(sc)
        for _ in range(35):
            runner.step()
        wp.synchronize()
        self.assertGreater(runner.free_steps, 0)
        self.assertGreater(runner.coupled_steps, 5)
        pq = sc.state_0.particle_q.numpy()
        bq = sc.state_0.body_q.numpy()
        self.assertTrue(np.all(np.isfinite(pq)))
        max_pen = max(0.0, -float(np.min(pq[:, 2] - bq[0, 2] - 0.025)))
        self.assertLess(max_pen, 0.03)


if __name__ == "__main__":
    unittest.main()
