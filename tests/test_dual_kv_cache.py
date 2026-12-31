import unittest

import numpy as np
import warp as wp

from coupling.benchmarks import build_admm_contacts, run_scene
from coupling.dual_kv_cache import DualKVCache, DualKVCacheADMM


class TestDualKVCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_hash_cache_insert_lookup_and_miss(self):
        dev = wp.get_device()
        cache = DualKVCache(capacity=1024, device=dev, ttl=1)
        n = 512
        a = wp.array(np.arange(n, dtype=np.int32), dtype=int, device=dev)
        b = wp.array((np.arange(n, dtype=np.int32) * 3 + 7), dtype=int, device=dev)
        w = wp.array(np.linspace(0.5, 2.5, n, dtype=np.float32), dtype=float, device=dev)
        lam = wp.array(np.stack([np.arange(n), -np.arange(n), np.ones(n)], axis=1).astype(np.float32), dtype=wp.vec3, device=dev)
        cnt = wp.array([n], dtype=int, device=dev)

        cache.store_active(cnt, a, b, w, lam)

        # Query half hits + half misses
        qa = np.concatenate([np.arange(256, dtype=np.int32), np.arange(5000, 5256, dtype=np.int32)])
        qb = np.concatenate([np.arange(256, dtype=np.int32) * 3 + 7, np.arange(256, dtype=np.int32)])
        out_lam = wp.zeros(512, dtype=wp.vec3, device=dev)
        out_w = wp.zeros(512, dtype=float, device=dev)
        cache.lookup_batch(
            wp.array(qa, dtype=int, device=dev),
            wp.array(qb, dtype=int, device=dev),
            out_w,
            out_lam,
        )
        got_lam = out_lam.numpy()
        got_w = out_w.numpy()
        np.testing.assert_allclose(got_lam[:256], lam.numpy()[:256], atol=1e-5)
        np.testing.assert_allclose(got_w[:256], w.numpy()[:256], atol=1e-5)
        np.testing.assert_allclose(got_lam[256:], 0.0, atol=1e-6)

    def test_ttl_retains_flickering_contact_and_expires(self):
        dev = wp.get_device()
        cache = DualKVCache(capacity=64, device=dev, ttl=2, ttl_decay=0.8)
        a = wp.array([3], dtype=int, device=dev)
        b = wp.array([9], dtype=int, device=dev)
        w = wp.array([1.0], dtype=float, device=dev)
        lam = wp.array([[10.0, 0.0, 0.0]], dtype=wp.vec3, device=dev)
        one = wp.array([1], dtype=int, device=dev)
        zero = wp.array([0], dtype=int, device=dev)

        # Step 0: active
        cache.store_active(one, a, b, w, lam)
        # Step 1: contact separates (0 active contacts stored into next ring slot)
        cache.store_active(zero, a, b, w, lam)

        # Step 2: contact returns -> should hit 1-step-old slot with decay 0.8
        out_w = wp.zeros(1, dtype=float, device=dev)
        out_lam = wp.zeros(1, dtype=wp.vec3, device=dev)
        cache.lookup_batch(a, b, out_w, out_lam)
        np.testing.assert_allclose(out_lam.numpy()[0, 0], 8.0, atol=1e-5)

        # Step 2 & 3 empty -> expired (beyond ttl=2)
        cache.store_active(zero, a, b, w, lam)
        out_lam.zero_()
        cache.lookup_batch(a, b, out_w, out_lam)
        np.testing.assert_allclose(out_lam.numpy()[0, 0], 0.0, atol=1e-6)

    def test_admm_parity_vram_and_cuda_graph(self):
        stock = build_admm_contacts(grid_n=16, admm_iterations=10)
        cached = build_admm_contacts(
            grid_n=16,
            admm_iterations=10,
            solver_cls=DualKVCacheADMM,
            solver_kwargs={"contacts_per_particle": 16, "ttl": 1},
        )
        ref = run_scene(stock, steps=35)
        got = run_scene(cached, steps=35, ref_positions=ref["positions"])
        self.assertTrue(got["finite"])
        self.assertLess(got["pos_rmse"], 5e-4)
        self.assertLess(cached.vram_mb, stock.vram_mb * 0.5)

        # Verify CUDA graph capture works cleanly
        with wp.ScopedCapture() as cap:
            cached.state_0.clear_forces()
            cached.solver.step(cached.state_0, cached.state_1, cached.control, cached.contacts, cached.dt)
            cached.state_0, cached.state_1 = cached.state_1, cached.state_0
            cached.state_0.clear_forces()
            cached.solver.step(cached.state_0, cached.state_1, cached.control, cached.contacts, cached.dt)
            cached.state_0, cached.state_1 = cached.state_1, cached.state_0
        wp.capture_launch(cap.graph)
        wp.synchronize()
        self.assertTrue(np.all(np.isfinite(cached.state_0.particle_q.numpy())))


if __name__ == "__main__":
    unittest.main()
