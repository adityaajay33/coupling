"""Tests for the standalone drop-in FastSolverCoupledADMM package on stock Newton."""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo, SolverSemiImplicit, SolverVBD, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from fast_admm import FastSolverCoupledADMM


def _has_mujoco() -> bool:
    try:
        import mujoco  # noqa: F401
        import mujoco_warp  # noqa: F401

        return True
    except ImportError:
        return False


def _build_rp_pp_drop_scene(n_side: int = 8, device: str = "cpu"):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tray = builder.add_link(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()),
        mass=2.0,
        inertia=wp.mat33(np.eye(3) * 0.02),
    )
    joint = builder.add_joint_ball(parent=-1, child=tray)
    builder.add_articulation([joint])
    cfg = newton.ModelBuilder.ShapeConfig(
        has_shape_collision=False, has_particle_collision=True
    )
    builder.add_shape_box(
        tray,
        xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.025), q=wp.quat_identity()),
        hx=0.5,
        hy=0.5,
        hz=0.025,
        cfg=cfg,
    )
    pa: list[int] = []
    pb: list[int] = []
    for ix in range(n_side):
        x = (ix - 0.5 * (n_side - 1)) * 0.052
        for iy in range(n_side):
            y = (iy - 0.5 * (n_side - 1)) * 0.052
            p = builder.add_particle(
                pos=(x, y, 0.06), vel=(0.0, 0.0, -0.5), mass=0.025, radius=0.025
            )
            (pa if ix < n_side // 2 else pb).append(p)
    builder.set_coloring([pa + pb])
    model = builder.finalize(device=device)
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0
    model.soft_contact_kf = 0.0
    model.soft_contact_mu = 0.0
    return model, pa, pb, tray, joint


def _build_cloth_attachment_scene(dim: int = 7, device: str = "cpu"):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_cloth_grid(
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
    ball = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 1.5 - 0.08), q=wp.quat_identity()),
        mass=0.5,
        inertia=wp.mat33(np.eye(3) * 5.0e-3),
    )
    ball_joint = builder.joint_count - 1
    builder.add_shape_sphere(ball, radius=0.08)
    builder.add_attachment_particle_body(
        center, ball, body_point=wp.vec3(0.0, 0.0, 0.08), stiffness=1.0e4
    )
    builder.color()
    model = builder.finalize(device=device)
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0
    return model, ball, ball_joint, center


class TestFastSolverCoupledADMM(unittest.TestCase):
    def test_default_matches_stock_admm_and_skips_unused_buffers(self):
        model, pa, pb, tray, joint = _build_rp_pp_drop_scene(n_side=6, device="cpu")
        entries = [
            SolverCoupled.Entry(
                "a", lambda v: SolverXPBD(v, iterations=2), particles=pa
            ),
            SolverCoupled.Entry(
                "b", lambda v: SolverXPBD(v, iterations=2), particles=pb
            ),
            SolverCoupled.Entry(
                "tray",
                lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                bodies=[tray],
                joints=[joint],
            ),
        ]
        pairs = [
            SolverCoupledADMM.ContactPair("a", "tray"),
            SolverCoupledADMM.ContactPair("b", "tray"),
            SolverCoupledADMM.ContactPair("a", "b"),
        ]
        stock = SolverCoupledADMM(
            model=model,
            entries=entries,
            coupling=SolverCoupledADMM.Config(
                iterations=2, rho=40.0, gamma=0.001, baumgarte=0.1, contact_pairs=pairs
            ),
        )
        fast = FastSolverCoupledADMM(
            model=model,
            entries=entries,
            coupling=FastSolverCoupledADMM.Config(
                iterations=2, rho=40.0, gamma=0.001, baumgarte=0.1, contact_pairs=pairs
            ),
        )
        pp_group = fast._admm_dynamic_pp_contact_groups[0]
        self.assertEqual(pp_group.capacity, len(pa) * len(pb))
        self.assertIsNone(pp_group.candidate_particle_ids_a)
        self.assertIsNone(pp_group.prev_lambda)
        self.assertEqual(fast._dual_caches[id(pp_group)].keys.dtype, wp.uint64)
        self.assertEqual(fast._draft_scratch, {})

        def rollout(solver):
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(8):
                s0.clear_forces()
                solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
                s0, s1 = s1, s0
            return s0.body_q.numpy().copy(), s0.particle_q.numpy().copy()

        b_stock, p_stock = rollout(stock)
        b_fast, p_fast = rollout(fast)
        np.testing.assert_allclose(b_fast, b_stock, atol=1.0e-5)
        np.testing.assert_allclose(p_fast, p_stock, atol=1.0e-5)

        # iterations=1 should skip draft scratch allocation even when subspace_draft_iterations > 0.
        fast_i1 = FastSolverCoupledADMM(
            model=model,
            entries=entries,
            coupling=FastSolverCoupledADMM.Config(
                iterations=1, subspace_draft_iterations=8
            ),
        )
        self.assertEqual(fast_i1._draft_scratch, {})

    def test_contact_max_per_particle_and_config_validation(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(
            xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 0.01),
        )
        shape_cfg = newton.ModelBuilder.ShapeConfig(
            has_shape_collision=False, has_particle_collision=True
        )
        for idx in range(10):
            builder.add_shape_sphere(
                body,
                xform=wp.transform(
                    p=wp.vec3(0.1 * idx, 0.0, 0.0), q=wp.quat_identity()
                ),
                radius=0.02,
                cfg=shape_cfg,
            )
        p_small = [
            builder.add_particle(
                pos=(0.0, 0.1 * i, 0.5), vel=wp.vec3(), mass=0.1, radius=0.02
            )
            for i in range(2)
        ]
        p_large = [
            builder.add_particle(
                pos=(0.5, 0.1 * i, 0.5), vel=wp.vec3(), mass=0.1, radius=0.02
            )
            for i in range(20)
        ]
        model = builder.finalize(device="cpu")
        entries = [
            SolverCoupled.Entry(
                "small", lambda v: SolverXPBD(v, iterations=1), particles=p_small
            ),
            SolverCoupled.Entry(
                "large", lambda v: SolverXPBD(v, iterations=1), particles=p_large
            ),
            SolverCoupled.Entry(
                "rigid",
                lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                bodies=[body],
            ),
        ]
        solver = FastSolverCoupledADMM(
            model=model,
            entries=entries,
            coupling=FastSolverCoupledADMM.Config(
                iterations=2,
                subspace_draft_iterations=np.int32(4),
                contact_max_per_particle=4,
                contact_pairs=[
                    SolverCoupledADMM.ContactPair("small", "large"),
                    SolverCoupledADMM.ContactPair("small", "rigid"),
                ],
            ),
        )
        self.assertEqual(
            solver._admm_dynamic_pp_contact_groups[0].capacity,
            len(p_small) * len(p_large),
        )
        self.assertEqual(
            solver._admm_dynamic_rp_contact_groups[0].capacity, len(p_small) * 4
        )

        for kwargs, msg in (
            ({"subspace_draft_iterations": -1}, "subspace_draft_iterations"),
            ({"subspace_draft_iterations": True}, "subspace_draft_iterations"),
            ({"contact_max_per_particle": 0}, "contact_max_per_particle"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, msg):
                FastSolverCoupledADMM(
                    model=model,
                    entries=entries,
                    coupling=FastSolverCoupledADMM.Config(**kwargs),
                )

    def test_masked_reset_dual_cache_exact_persistence(self):
        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        world.add_particle(pos=(-0.04, 0.0, 0.0), vel=wp.vec3(), mass=1.0, radius=0.05)
        world.add_particle(pos=(0.04, 0.0, 0.0), vel=wp.vec3(), mass=1.0, radius=0.05)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world)
        builder.add_world(
            world, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity())
        )
        model = builder.finalize(device="cpu")
        solver = FastSolverCoupledADMM(
            model,
            [
                SolverCoupled.Entry(
                    "a",
                    lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                    particles=(0, 2),
                ),
                SolverCoupled.Entry(
                    "b",
                    lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                    particles=(1, 3),
                ),
            ],
            FastSolverCoupledADMM.Config(
                iterations=2,
                rho=30.0,
                contact_pairs=[SolverCoupledADMM.ContactPair("a", "b")],
            ),
        )
        state = model.state()
        solver._refresh_collision_contact_groups(state)
        group = solver._admm_dynamic_pp_contact_groups[0]
        active = np.flatnonzero(group.active.numpy())
        self.assertEqual(active.size, 2)
        worlds_before = model.particle_world.numpy()[
            group.particle_ids_a.numpy()[active]
        ]
        lam = np.zeros_like(group.lambda_.numpy())
        for row, wid in zip(active, worlds_before, strict=True):
            lam[row] = np.array(
                [5.0, 0.0, 0.0] if wid == 0 else [7.0, 0.0, 0.0], dtype=np.float32
            )
        group.lambda_.assign(lam)

        solver.reset(
            state,
            world_mask=wp.array(
                (True, False, False), dtype=wp.bool, device=model.device
            ),
            flags=0,
        )
        solver._refresh_collision_contact_groups(state)
        active_after = np.flatnonzero(group.active.numpy())
        worlds = model.particle_world.numpy()[
            group.particle_ids_a.numpy()[active_after]
        ]
        lam_after = group.lambda_.numpy()[active_after]
        np.testing.assert_allclose(lam_after[worlds == 0], 0.0, atol=1.0e-6)
        np.testing.assert_allclose(
            lam_after[worlds == 1], [[7.0, 0.0, 0.0]], atol=1.0e-5
        )

    def test_draft_preserves_kinematic_locked_and_inactive_entities(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        kin_body = builder.add_body(
            xform=wp.transform(p=wp.vec3(0.0, 0.0, 1.0), q=wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 0.05),
        )
        builder.body_flags[kin_body] = int(newton.BodyFlags.KINEMATIC)
        locked_body = builder.add_body(
            xform=wp.transform(p=wp.vec3(0.5, 0.0, 1.0), q=wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 0.05),
        )
        dyn_body = builder.add_body(
            xform=wp.transform(p=wp.vec3(1.0, 0.0, 1.0), q=wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 0.05),
        )
        p_dyn_a = builder.add_particle(
            pos=(0.0, 0.0, 0.9), vel=wp.vec3(), mass=0.1, radius=0.01
        )
        p_dyn_b = builder.add_particle(
            pos=(0.5, 0.0, 0.9), vel=wp.vec3(), mass=0.1, radius=0.01
        )
        p_kin = builder.add_particle(
            pos=(1.0, 0.0, 0.9), vel=wp.vec3(), mass=0.1, radius=0.01
        )
        p_inactive = builder.add_particle(
            pos=(1.0, 0.1, 0.9), vel=wp.vec3(), mass=0.1, radius=0.01
        )
        builder.particle_flags[p_kin] = int(
            newton.ParticleFlags.ACTIVE | newton.ParticleFlags.KINEMATIC
        )
        builder.particle_flags[p_inactive] = 0
        builder.add_attachment_particle_body(
            p_dyn_a, kin_body, body_point=wp.vec3(0.0, 0.0, -0.1), stiffness=1.0e4
        )
        builder.add_attachment_particle_body(
            p_dyn_b, locked_body, body_point=wp.vec3(0.0, 0.0, -0.1), stiffness=1.0e4
        )
        builder.add_attachment_particle_body(
            p_kin, dyn_body, body_point=wp.vec3(0.0, 0.0, -0.1), stiffness=1.0e4
        )
        builder.add_attachment_particle_body(
            p_inactive, dyn_body, body_point=wp.vec3(0.0, 0.1, -0.1), stiffness=1.0e4
        )
        model = builder.finalize(device="cpu")
        inv_inertia = model.body_inv_inertia.numpy()
        inv_inertia[locked_body] = 0.0
        model.body_inv_inertia.assign(inv_inertia)

        solver = FastSolverCoupledADMM(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    "rigid",
                    lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                    bodies=[kin_body, locked_body, dyn_body],
                ),
                SolverCoupled.Entry(
                    "particles",
                    lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                    particles=[p_dyn_a, p_dyn_b, p_kin, p_inactive],
                ),
            ],
            coupling=FastSolverCoupledADMM.Config(
                iterations=2,
                rho=50.0,
                gamma=0.2,
                baumgarte=0.2,
                subspace_draft_iterations=8,
            ),
        )
        s0, s1, ctrl = model.state(), model.state(), model.control()
        ctrl.particle_target_q = wp.clone(s0.particle_q)
        for _ in range(5):
            s0.clear_forces()
            solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
            s0, s1 = s1, s0

        self.assertTrue(np.all(np.isfinite(s0.body_qd.numpy())))
        self.assertTrue(np.all(np.isfinite(s0.particle_qd.numpy())))
        np.testing.assert_allclose(s0.body_qd.numpy()[kin_body], 0.0, atol=1.0e-6)
        np.testing.assert_allclose(
            s0.body_qd.numpy()[locked_body, 3:], 0.0, atol=1.0e-6
        )
        np.testing.assert_allclose(s0.particle_qd.numpy()[p_kin], 0.0, atol=1.0e-6)
        np.testing.assert_allclose(s0.particle_qd.numpy()[p_inactive], 0.0, atol=1.0e-6)

    def test_draft_idempotent_without_coupling(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 0.01),
        )
        particle = builder.add_particle(
            pos=(1.0, 0.0, 2.0), vel=(0.0, 0.0, 0.0), mass=0.1, radius=0.01
        )
        model = builder.finalize(device="cpu")
        entries = [
            SolverCoupled.Entry(
                "r",
                lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                bodies=[body],
            ),
            SolverCoupled.Entry(
                "p", lambda v: SolverXPBD(v, iterations=2), particles=[particle]
            ),
        ]
        results = []
        for draft_iters in (0, 8):
            solver = FastSolverCoupledADMM(
                model,
                entries,
                FastSolverCoupledADMM.Config(
                    iterations=2, gamma=0.1, subspace_draft_iterations=draft_iters
                ),
            )
            s0, s1, ctrl = model.state(), model.state(), model.control()
            for _ in range(5):
                s0.clear_forces()
                solver.step(s0, s1, ctrl, None, 1.0 / 60.0)
                s0, s1 = s1, s0
            results.append((s0.body_q.numpy().copy(), s0.particle_q.numpy().copy()))
        np.testing.assert_allclose(results[0][0], results[1][0], atol=1.0e-6)
        np.testing.assert_allclose(results[0][1], results[1][1], atol=1.0e-6)

    def test_draft_reduces_cloth_attachment_error(self):
        def run(iters: int, draft_iters: int):
            model, ball, ball_joint, _ = _build_cloth_attachment_scene(
                dim=7, device="cpu"
            )
            solver = FastSolverCoupledADMM(
                model=model,
                entries=[
                    SolverCoupled.Entry(
                        "rigid",
                        lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                        bodies=[ball],
                        joints=[ball_joint],
                    ),
                    SolverCoupled.Entry(
                        "cloth",
                        lambda v: SolverVBD(v, iterations=6),
                        particles=list(range(model.particle_count)),
                    ),
                ],
                coupling=FastSolverCoupledADMM.Config(
                    iterations=iters,
                    rho=80.0,
                    gamma=0.05,
                    baumgarte=0.2,
                    subspace_draft_iterations=draft_iters,
                ),
            )
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(20):
                s0.clear_forces()
                solver.step(s0, s1, ctrl, None, 1.0 / 240.0)
                s0, s1 = s1, s0
            return s0.body_q.numpy().copy(), s0.particle_q.numpy().copy()

        ref_b, ref_p = run(iters=20, draft_iters=0)
        stk_b, stk_p = run(iters=2, draft_iters=0)
        opt_b, opt_p = run(iters=2, draft_iters=8)
        err_stock = float(np.sqrt(np.mean((stk_p - ref_p) ** 2))) + float(
            np.linalg.norm(stk_b[0, :3] - ref_b[0, :3])
        )
        err_opt = float(np.sqrt(np.mean((opt_p - ref_p) ** 2))) + float(
            np.linalg.norm(opt_b[0, :3] - ref_b[0, :3])
        )
        self.assertLess(err_opt, 0.5 * err_stock)

    @unittest.skipUnless(
        _has_mujoco() and wp.is_cuda_available(), "Requires MuJoCo and CUDA"
    )
    def test_draft_with_mujoco_joint_space_solver(self):
        def run(iters: int, draft_iters: int):
            model, ball, ball_joint, _ = _build_cloth_attachment_scene(
                dim=5, device="cuda:0"
            )
            solver = FastSolverCoupledADMM(
                model=model,
                entries=[
                    SolverCoupled.Entry(
                        "rigid",
                        lambda v: SolverMuJoCo(v, use_mujoco_contacts=False, njmax=20),
                        bodies=[ball],
                        joints=[ball_joint],
                    ),
                    SolverCoupled.Entry(
                        "cloth",
                        lambda v: SolverVBD(v, iterations=4),
                        particles=list(range(model.particle_count)),
                    ),
                ],
                coupling=FastSolverCoupledADMM.Config(
                    iterations=iters,
                    rho=60.0,
                    gamma=0.05,
                    baumgarte=0.2,
                    subspace_draft_iterations=draft_iters,
                ),
            )
            if draft_iters > 0:
                self.assertTrue(
                    solver._draft_scratch["rigid"].uses_joint_space_body_velocities
                )
            s0, s1, ctrl = model.state(), model.state(), model.control()
            contacts = newton.CollisionPipeline(model).contacts()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(15):
                s0.clear_forces()
                solver.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
                s0, s1 = s1, s0
            return s0.body_q.numpy().copy(), s0.particle_q.numpy().copy()

        ref_b, ref_p = run(iters=20, draft_iters=0)
        stk_b, stk_p = run(iters=3, draft_iters=0)
        opt_b, opt_p = run(iters=3, draft_iters=8)
        err_stock = float(np.sqrt(np.mean((stk_p - ref_p) ** 2))) + float(
            np.linalg.norm(stk_b[0, :3] - ref_b[0, :3])
        )
        err_opt = float(np.sqrt(np.mean((opt_p - ref_p) ** 2))) + float(
            np.linalg.norm(opt_b[0, :3] - ref_b[0, :3])
        )
        self.assertLess(err_opt, 0.2 * err_stock)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph capture requires CUDA")
    def test_cuda_graph_capture_rp_pp_and_draft(self):
        model, pa, pb, tray, joint = _build_rp_pp_drop_scene(n_side=6, device="cuda:0")
        solver = FastSolverCoupledADMM(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    "a", lambda v: SolverXPBD(v, iterations=2), particles=pa
                ),
                SolverCoupled.Entry(
                    "b", lambda v: SolverXPBD(v, iterations=2), particles=pb
                ),
                SolverCoupled.Entry(
                    "tray",
                    lambda v: SolverSemiImplicit(v, enable_tri_contact=False),
                    bodies=[tray],
                    joints=[joint],
                ),
            ],
            coupling=FastSolverCoupledADMM.Config(
                iterations=2,
                rho=45.0,
                gamma=0.001,
                baumgarte=0.1,
                subspace_draft_iterations=6,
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
        with wp.ScopedCapture(device="cuda:0") as capture:
            s0.clear_forces()
            solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
            s1.clear_forces()
            solver.step(s1, s0, ctrl, None, 1.0 / 120.0)
        self.assertIsNotNone(capture.graph)
        for _ in range(5):
            wp.capture_launch(capture.graph)
        wp.synchronize_device("cuda:0")
        self.assertTrue(np.all(np.isfinite(s0.particle_q.numpy())))
        self.assertTrue(np.all(np.isfinite(s0.body_q.numpy())))
        self.assertGreater(solver.collision_contact_count_max, 0)


if __name__ == "__main__":
    unittest.main()
