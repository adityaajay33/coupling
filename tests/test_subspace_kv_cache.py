import unittest

import numpy as np
import warp as wp

from coupling.benchmarks import build_admm_cloth_attach, build_admm_contacts, run_scene
from coupling.subspace_kv_cache import (
    SpeculativeSubspaceADMM,
    update_body_secant_kv_kernel,
    update_particle_secant_kv_kernel,
)


class TestSpeculativeSubspaceKV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_secant_kv_learns_stiff_particle_and_pinned_body(self):
        dev = wp.get_device()
        # Particle with true compliance 0.25 * (dt/m) where dt/m = 0.4
        dt = 0.01
        m = wp.array([0.025], dtype=float, device=dev)
        pm = wp.array([0.0], dtype=float, device=dev)
        c_p = wp.array([dt / 0.025], dtype=float, device=dev)
        f_base = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        f_ver = wp.array([[0.0, 0.0, 10.0]], dtype=wp.vec3, device=dev)
        v_base = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        v_ver = wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3, device=dev)
        for _ in range(15):
            wp.launch(update_particle_secant_kv_kernel, dim=1, inputs=[dt, 0.5, m, pm, f_base, f_ver, v_base, v_ver, v_base, v_base, c_p], device=dev)
        self.assertAlmostEqual(float(c_p.numpy()[0]), 0.1, places=3)

        # Curvature admission gate: opposing dv (dot(df, dv) < 0) must NOT poison compliance!
        v_flip = wp.array([[0.0, 0.0, -2.0]], dtype=wp.vec3, device=dev)
        wp.launch(update_particle_secant_kv_kernel, dim=1, inputs=[dt, 0.5, m, pm, f_base, f_ver, v_base, v_flip, v_base, v_base, c_p], device=dev)
        self.assertAlmostEqual(float(c_p.numpy()[0]), 0.1, places=3)

        # Ball-jointed body: large linear force gives zero linear dv, torque gives angular dw
        bm = wp.array([2.0], dtype=float, device=dev)
        bi = wp.array([0.2], dtype=float, device=dev)
        bpm = wp.array([0.0], dtype=float, device=dev)
        bpi = wp.array([0.0], dtype=float, device=dev)
        c_lin = wp.array([dt / 2.0], dtype=float, device=dev)
        c_ang = wp.array([dt / 0.2], dtype=float, device=dev)
        bf0 = wp.array([wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector, device=dev)
        bf1 = wp.array([wp.spatial_vector(0.0, 0.0, 20.0, 5.0, 0.0, 0.0)], dtype=wp.spatial_vector, device=dev)
        bv0 = wp.array([wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector, device=dev)
        bv1 = wp.array([wp.spatial_vector(0.0, 0.0, 0.0, 0.25, 0.0, 0.0)], dtype=wp.spatial_vector, device=dev)
        for _ in range(20):
            wp.launch(update_body_secant_kv_kernel, dim=1, inputs=[dt, 0.5, bm, bi, bpm, bpi, bf0, bf1, bv0, bv1, bv0, bv0, c_lin, c_ang], device=dev)
        self.assertLess(float(c_lin.numpy()[0]), 1e-4)
        self.assertAlmostEqual(float(c_ang.numpy()[0]), 0.05, places=3)

    def test_speculative_admm_contacts_accuracy_and_graph(self):
        ref = run_scene(build_admm_contacts(grid_n=12, admm_iterations=24), steps=35)
        for kw in (
            {"draft_iters": 10, "verify_rounds": 1, "learn_secant": False},
            {"draft_iters": 5, "verify_rounds": 2, "learn_secant": True},
        ):
            sc = build_admm_contacts(grid_n=12, admm_iterations=12, solver_cls=SpeculativeSubspaceADMM, solver_kwargs=kw)
            got = run_scene(sc, steps=35, ref_positions=ref["positions"])
            self.assertTrue(got["finite"])
            self.assertLess(got["max_penetration"], 0.03)
            self.assertLess(got["pos_rmse"], 1e-3)

        with wp.ScopedCapture() as cap:
            sc.state_0.clear_forces()
            sc.solver.step(sc.state_0, sc.state_1, sc.control, sc.contacts, sc.dt)
            sc.state_0, sc.state_1 = sc.state_1, sc.state_0
            sc.state_0.clear_forces()
            sc.solver.step(sc.state_0, sc.state_1, sc.control, sc.contacts, sc.dt)
            sc.state_0, sc.state_1 = sc.state_1, sc.state_0
        wp.capture_launch(cap.graph)
        wp.synchronize()
        self.assertTrue(np.all(np.isfinite(sc.state_0.particle_q.numpy())))

    def test_speculative_admm_cloth_attach_stability(self):
        ref = run_scene(build_admm_cloth_attach(cloth_dim=14, admm_iterations=16), steps=60)
        sc = build_admm_cloth_attach(
            cloth_dim=14,
            admm_iterations=6,
            solver_cls=SpeculativeSubspaceADMM,
            solver_kwargs={"draft_iters": 8, "verify_rounds": 1, "learn_secant": True},
        )
        got = run_scene(sc, steps=60, ref_positions=ref["positions"])
        self.assertTrue(got["finite"])
        self.assertLess(got["attach_err"], 0.05)
        self.assertLess(got["pos_rmse"], 0.02)


if __name__ == "__main__":
    unittest.main()
