import unittest

import numpy as np
import warp as wp

from coupling.benchmarks import build_proxy_cloth_bed, build_proxy_vbd_mpm, run_scene
from coupling.proxy_kv_accel import AndersonKVCache, ProxyKVAccelerated


class TestProxyKVAccel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_anderson_kv_solves_unstable_coupled_linear_map(self):
        """Even when fixed-point map H(f) = A f + b diverges (|eig(A)| > 1), Anderson KV converges."""
        dev = wp.get_device()
        # 2-particle 3D linear operator with eigenvalues up to -2.0 (plain fixed-point diverges!)
        A = np.diag([-2.0, -1.5, -0.8, -1.8, -0.5, -1.2]).astype(np.float32)
        b = np.array([1.0, -2.0, 0.5, 0.8, 1.5, -1.0], dtype=np.float32)
        f_star = np.linalg.solve(np.eye(6, dtype=np.float32) - A, b)

        ids = wp.array([0, 1], dtype=int, device=dev)
        cache = AndersonKVCache(proxy_count=2, dtype=wp.vec3, device=dev, window_m=4, omega0=0.2, reg=1e-6)
        f_in = wp.zeros(2, dtype=wp.vec3, device=dev)
        f_out = wp.zeros(2, dtype=wp.vec3, device=dev)

        for _ in range(12):
            f_prev = f_in.numpy().reshape(6)
            h_val = (A @ f_prev + b).reshape(2, 3)
            f_out.assign(h_val)
            cache.step(ids, f_in, f_out)
            wp.copy(f_in, f_out)

        np.testing.assert_allclose(f_in.numpy().reshape(6), f_star, atol=1e-3)

    def test_proxy_kv_cloth_bed_accuracy_and_graph(self):
        ref = run_scene(
            build_proxy_cloth_bed(cloth_dim=14, bed_xy=5, bed_z=3, proxy_iterations=8, relaxation_mode="aitken", relaxation=0.5),
            steps=60,
        )
        sc = build_proxy_cloth_bed(
            cloth_dim=14,
            bed_xy=5,
            bed_z=3,
            proxy_iterations=2,
            solver_cls=ProxyKVAccelerated,
            solver_kwargs={"window_m": 4, "omega0": 0.5, "pred_beta": 0.0, "persist_across_steps": True},
        )
        got = run_scene(sc, steps=60, ref_positions=ref["positions"])
        self.assertTrue(got["finite"])
        self.assertLess(got["pos_rmse"], 5e-4)

        with wp.ScopedCapture() as cap:
            sc.state_0.clear_forces()
            sc.collision_pipeline.collide(sc.state_0, sc.contacts)
            sc.solver.step(sc.state_0, sc.state_1, sc.control, sc.contacts, sc.dt)
            sc.state_0, sc.state_1 = sc.state_1, sc.state_0
            sc.state_0.clear_forces()
            sc.collision_pipeline.collide(sc.state_0, sc.contacts)
            sc.solver.step(sc.state_0, sc.state_1, sc.control, sc.contacts, sc.dt)
            sc.state_0, sc.state_1 = sc.state_1, sc.state_0
        wp.capture_launch(cap.graph)
        wp.synchronize()
        self.assertTrue(np.all(np.isfinite(sc.state_0.particle_q.numpy())))

    def test_proxy_kv_vbd_mpm_stays_stable(self):
        sc = build_proxy_vbd_mpm(
            proxy_iterations=1,
            voxel_size=0.14,
            solver_cls=ProxyKVAccelerated,
            solver_kwargs={"window_m": 4, "omega0": 0.6, "pred_beta": 0.5, "persist_across_steps": True},
        )
        got = run_scene(sc, steps=20)
        self.assertTrue(got["finite"])
        self.assertGreater(got["min_z"], -0.15)


if __name__ == "__main__":
    unittest.main()
