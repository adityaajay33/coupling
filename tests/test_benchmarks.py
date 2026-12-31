import unittest

import warp as wp

from coupling.benchmarks import (
    build_admm_cloth_attach,
    build_admm_contacts,
    build_proxy_cloth_bed,
    build_proxy_vbd_mpm,
    run_scene,
)
from coupling.profiler import profile_coupled_solver


class TestBenchmarksAndProfiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_admm_contacts_supports_particles(self):
        scene = build_admm_contacts(grid_n=8, admm_iterations=8)
        metrics = run_scene(scene, steps=30)
        self.assertTrue(metrics["finite"])
        self.assertLess(metrics["max_penetration"], 0.03)
        self.assertLess(metrics["tray_drift"], 0.05)

    def test_admm_cloth_attach_keeps_payload_bound(self):
        scene = build_admm_cloth_attach(cloth_dim=10, admm_iterations=4)
        metrics = run_scene(scene, steps=30)
        self.assertTrue(metrics["finite"])
        self.assertLess(metrics["attach_err"], 0.15)

    def test_proxy_cloth_bed_supports_particles(self):
        scene = build_proxy_cloth_bed(cloth_dim=12, bed_xy=4, bed_z=2, proxy_iterations=2)
        metrics = run_scene(scene, steps=30)
        self.assertTrue(metrics["finite"])
        self.assertGreater(metrics["min_z"], -0.1)

    def test_proxy_vbd_mpm_stays_bounded(self):
        scene = build_proxy_vbd_mpm(proxy_iterations=2, voxel_size=0.14)
        metrics = run_scene(scene, steps=15)
        self.assertTrue(metrics["finite"])
        self.assertGreater(metrics["min_z"], -0.15)

    def test_phase_profiler_reports_breakdown(self):
        scene = build_admm_contacts(grid_n=8, admm_iterations=4)
        report = profile_coupled_solver(scene, warmup=3, steps=5)
        self.assertGreater(report["total_step_ms"], 0.0)
        self.assertGreater(report["phases_ms"]["subsolver_step"], 0.0)
        self.assertGreater(report["phases_ms"]["collision_fill"], 0.0)


if __name__ == "__main__":
    unittest.main()
