"""TDD tests for minimal Injection 1 (Speculative Subspace Draft) + Injection 2 (Bounded Hash Dual Warm-Start) on Newton SolverCoupledADMM."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp
import newton
from newton.solvers import SolverSemiImplicit, SolverVBD, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM


def _device() -> str:
    return "cuda:0" if wp.is_cuda_available() else "cpu"


def _build_rp_pp_drop_scene(n_side: int = 8, device: str | None = None):
    dev = device or _device()
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tray = b.add_link(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()),
        mass=2.0,
        inertia=wp.mat33(np.eye(3) * 0.02),
    )
    j = b.add_joint_ball(parent=-1, child=tray)
    b.add_articulation([j])
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    b.add_shape_box(tray, xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.025), q=wp.quat_identity()), hx=0.5, hy=0.5, hz=0.025, cfg=cfg)
    pa, pb = [], []
    r = 0.025
    for ix in range(n_side):
        x = (ix - 0.5 * (n_side - 1)) * 0.052
        for iy in range(n_side):
            y = (iy - 0.5 * (n_side - 1)) * 0.052
            p = b.add_particle(pos=(x, y, 0.06), vel=(0.0, 0.0, -0.5), mass=0.025, radius=r)
            (pa if ix < n_side // 2 else pb).append(p)
    b.set_coloring([pa + pb])
    model = b.finalize(device=dev)
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0
    model.soft_contact_kf = 0.0
    model.soft_contact_mu = 0.0
    return model, pa, pb, tray, j


def _build_cloth_ball_scene(dim: int = 9, device: str | None = None):
    dev = device or _device()
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    b.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 1.5),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        fix_left=True,
        fix_right=True,
        dim_x=dim,
        dim_y=dim,
        cell_x=0.8 / dim,
        cell_y=0.8 / dim,
        mass=0.04,
        tri_ke=2.0e3,
        tri_ka=2.0e3,
        tri_kd=20.0,
        edge_ke=0.05,
        edge_kd=0.005,
        particle_radius=0.01,
    )
    center = (dim // 2) * (dim + 1) + (dim // 2)
    ball = b.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 1.5 - 0.08), q=wp.quat_identity()),
        mass=0.5,
        inertia=wp.mat33(np.eye(3) * 5.0e-3),
    )
    ball_j = b.joint_count - 1
    b.add_shape_sphere(ball, radius=0.08)
    b.add_attachment_particle_body(center, ball, body_point=wp.vec3(0.0, 0.0, 0.08), stiffness=1.0e4)
    b.color()
    model = b.finalize(device=dev)
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0
    return model, ball, ball_j, center


def _run_cloth(iters: int, draft_iters: int = 0, secant_alpha: float = 0.0, steps: int = 20):
    model, ball, ball_j, center = _build_cloth_ball_scene()
    solver = SolverCoupledADMM(
        model=model,
        entries=[
            SolverCoupled.Entry("rigid", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), bodies=[ball], joints=[ball_j]),
            SolverCoupled.Entry("cloth", lambda v: SolverVBD(v, iterations=6), particles=list(range(model.particle_count))),
        ],
        coupling=SolverCoupledADMM.Config(
            iterations=iters,
            rho=80.0,
            gamma=0.05,
            baumgarte=0.2,
            subspace_draft_iterations=draft_iters,
            subspace_secant_alpha=secant_alpha,
        ),
    )
    s0, s1, ctrl = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    for _ in range(steps):
        s0.clear_forces()
        solver.step(s0, s1, ctrl, None, 1.0 / 240.0)
        s0, s1 = s1, s0
    return s0.body_q.numpy().copy(), s0.particle_q.numpy().copy(), solver


class TestNewtonAdmmPatch(unittest.TestCase):
    def test_config_rejects_invalid_patch_options(self):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        b.add_particle(pos=(-0.5, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        b.add_particle(pos=(0.5, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        model = b.finalize(device="cpu")
        entries = [
            SolverCoupled.Entry("a", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), particles=[0]),
            SolverCoupled.Entry("b", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), particles=[1]),
        ]
        for kwargs in (
            {"subspace_draft_iterations": -1},
            {"subspace_draft_iterations": True},
            {"subspace_secant_alpha": -0.1},
            {"subspace_secant_alpha": 1.5},
            {"contact_max_per_particle": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SolverCoupledADMM(model, entries, SolverCoupledADMM.Config(**kwargs))

    def test_injection2_bounded_capacity_and_no_quadratic_candidates(self):
        model, pa, pb, tray, j = _build_rp_pp_drop_scene(n_side=12)  # 72 vs 72 particles -> 5184 dense PP
        solver = SolverCoupledADMM(
            model=model,
            entries=[
                SolverCoupled.Entry("a", lambda v: SolverXPBD(v, iterations=2), particles=pa),
                SolverCoupled.Entry("b", lambda v: SolverXPBD(v, iterations=2), particles=pb),
                SolverCoupled.Entry("tray", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), bodies=[tray], joints=[j]),
            ],
            coupling=SolverCoupledADMM.Config(
                iterations=2,
                rho=40.0,
                gamma=0.001,
                baumgarte=0.1,
                contact_max_per_particle=8,
                contact_pairs=[
                    SolverCoupledADMM.ContactPair("a", "tray"),
                    SolverCoupledADMM.ContactPair("b", "tray"),
                    SolverCoupledADMM.ContactPair("a", "b"),
                ],
            ),
        )
        pp_group = solver._admm_dynamic_pp_contact_groups[0]
        self.assertLessEqual(pp_group.capacity, len(pa) * 8)
        self.assertLess(pp_group.capacity, len(pa) * len(pb))
        self.assertIsNone(pp_group.candidate_particle_ids_a)
        self.assertIsNotNone(pp_group.dual_cache_keys)

    def test_injection2_masked_world_reset_persists_across_refresh(self):
        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        world.add_particle(pos=(-0.04, 0.0, 0.0), vel=wp.vec3(), mass=1.0, radius=0.05)
        world.add_particle(pos=(0.04, 0.0, 0.0), vel=wp.vec3(), mass=1.0, radius=0.05)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world)
        builder.add_world(world, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()))
        model = builder.finalize(device=_device())
        solver = SolverCoupledADMM(
            model,
            [
                SolverCoupled.Entry("a", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), particles=(0, 2)),
                SolverCoupled.Entry("b", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), particles=(1, 3)),
            ],
            SolverCoupledADMM.Config(
                iterations=2,
                rho=30.0,
                contact_pairs=[SolverCoupledADMM.ContactPair("a", "b")],
            ),
        )
        s0 = model.state()
        solver._refresh_collision_contact_groups(s0)
        group = solver._admm_dynamic_pp_contact_groups[0]
        active = np.flatnonzero(group.active.numpy())
        self.assertEqual(active.size, 2)
        lam = np.zeros_like(group.lambda_.numpy())
        lam[active] = np.array([[5.0, 0.0, 0.0], [7.0, 0.0, 0.0]], dtype=np.float32)
        group.lambda_.assign(lam)

        # Reset world 0 only, then refresh contacts: world 0 warm-start must be 0, world 1 preserved!
        solver.reset(s0, world_mask=wp.array((True, False, False), dtype=wp.bool, device=model.device), flags=0)
        solver._refresh_collision_contact_groups(s0)
        active2 = np.flatnonzero(group.active.numpy())
        ids_a = group.particle_ids_a.numpy()[active2]
        worlds = model.particle_world.numpy()[ids_a]
        lam2 = group.lambda_.numpy()[active2]
        np.testing.assert_allclose(lam2[worlds == 0], 0.0, atol=1e-6)
        self.assertGreater(float(np.linalg.norm(lam2[worlds == 1])), 1.0)

    def test_injection1_subspace_draft_beats_equal_budget_stock_on_cloth_attachment(self):
        ref_b, ref_p, _ = _run_cloth(iters=20, draft_iters=0, steps=20)
        stk_b, stk_p, _ = _run_cloth(iters=2, draft_iters=0, steps=20)
        opt_b, opt_p, _ = _run_cloth(iters=2, draft_iters=8, secant_alpha=0.5, steps=20)

        err_stock = float(np.sqrt(np.mean((stk_p - ref_p) ** 2))) + float(np.linalg.norm(stk_b[0, :3] - ref_b[0, :3]))
        err_opt = float(np.sqrt(np.mean((opt_p - ref_p) ** 2))) + float(np.linalg.norm(opt_b[0, :3] - ref_b[0, :3]))
        self.assertLess(err_opt, 0.5 * err_stock, f"Expected speculative draft to cut error by >2x: opt={err_opt:.5f} vs stock={err_stock:.5f}")

    def test_injection1_zero_coupling_idempotent(self):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        p = b.add_particle(pos=(1.0, 0.0, 2.0), vel=(0.0, 0.0, 0.0), mass=0.1, radius=0.01)
        model = b.finalize(device=_device())
        entries = [
            SolverCoupled.Entry("r", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), bodies=[body]),
            SolverCoupled.Entry("p", lambda v: SolverXPBD(v, iterations=2), particles=[p]),
        ]
        s_ref = SolverCoupledADMM(model, entries, SolverCoupledADMM.Config(iterations=2, gamma=0.1))
        s_opt = SolverCoupledADMM(
            model,
            entries,
            SolverCoupledADMM.Config(iterations=2, gamma=0.1, subspace_draft_iterations=8, subspace_secant_alpha=0.5),
        )
        out = []
        for slv in (s_ref, s_opt):
            s0, s1, ctrl = model.state(), model.state(), model.control()
            for _ in range(5):
                s0.clear_forces()
                slv.step(s0, s1, ctrl, None, 1.0 / 60.0)
                s0, s1 = s1, s0
            out.append((s0.body_q.numpy().copy(), s0.particle_q.numpy().copy()))
        np.testing.assert_allclose(out[0][0], out[1][0], atol=1e-6)
        np.testing.assert_allclose(out[0][1], out[1][1], atol=1e-6)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph capture requires CUDA")
    def test_cuda_graph_capture_injection1_and_injection2(self):
        model, pa, pb, tray, j = _build_rp_pp_drop_scene(n_side=6, device="cuda:0")
        solver = SolverCoupledADMM(
            model=model,
            entries=[
                SolverCoupled.Entry("a", lambda v: SolverXPBD(v, iterations=2), particles=pa),
                SolverCoupled.Entry("b", lambda v: SolverXPBD(v, iterations=2), particles=pb),
                SolverCoupled.Entry("tray", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), bodies=[tray], joints=[j]),
            ],
            coupling=SolverCoupledADMM.Config(
                iterations=2,
                rho=45.0,
                gamma=0.001,
                baumgarte=0.1,
                subspace_draft_iterations=6,
                subspace_secant_alpha=0.5,
                contact_max_per_particle=8,
                contact_pairs=[
                    SolverCoupledADMM.ContactPair("a", "tray"),
                    SolverCoupledADMM.ContactPair("b", "tray"),
                    SolverCoupledADMM.ContactPair("a", "b"),
                ],
            ),
        )
        s0, s1, ctrl = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        # Warmup once before graph capture
        for _ in range(2):
            s0.clear_forces()
            solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
            s0, s1 = s1, s0
        wp.synchronize_device("cuda:0")

        with wp.ScopedCapture(device="cuda:0") as cap:
            s0.clear_forces()
            solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
            s1.clear_forces()
            solver.step(s1, s0, ctrl, None, 1.0 / 120.0)
        self.assertIsNotNone(cap.graph)
        for _ in range(5):
            wp.capture_launch(cap.graph)
        wp.synchronize_device("cuda:0")
        self.assertTrue(np.all(np.isfinite(s0.particle_q.numpy())))
        self.assertTrue(np.all(np.isfinite(s0.body_q.numpy())))
        self.assertGreater(solver.collision_contact_count_max, 0)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph capture requires CUDA")
    def test_zero_warmup_graph_capture_persists_secant_compliance(self):
        """Zero-warmup CUDA graph capture must not re-initialize and wipe learned secant compliance."""
        model, ball, ball_j, center = _build_cloth_ball_scene(dim=7, device="cuda:0")
        solver = SolverCoupledADMM(
            model=model,
            entries=[
                SolverCoupled.Entry("rigid", lambda v: SolverSemiImplicit(v, enable_tri_contact=False), bodies=[ball], joints=[ball_j]),
                SolverCoupled.Entry("cloth", lambda v: SolverVBD(v, iterations=4), particles=list(range(model.particle_count))),
            ],
            coupling=SolverCoupledADMM.Config(
                iterations=2, rho=80.0, gamma=0.05, baumgarte=0.2,
                subspace_draft_iterations=6, subspace_secant_alpha=0.5,
            ),
        )
        s0, s1, ctrl = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        c_init = solver._admm_buffers["cloth"].spec_particle_c.numpy()[center]

        # Capture with ZERO warmup steps (as Newton examples do!)
        with wp.ScopedCapture(device="cuda:0") as cap:
            s0.clear_forces()
            solver.step(s0, s1, ctrl, None, 1.0 / 240.0)
            s1.clear_forces()
            solver.step(s1, s0, ctrl, None, 1.0 / 240.0)
        for _ in range(5):
            wp.capture_launch(cap.graph)
        wp.synchronize_device("cuda:0")
        c_after = solver._admm_buffers["cloth"].spec_particle_c.numpy()[center]
        self.assertLess(c_after, c_init * 0.99, f"Secant compliance was not persisted across captured launches: init={c_init}, after={c_after}")


if __name__ == "__main__":
    unittest.main()
