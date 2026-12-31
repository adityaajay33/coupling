"""Pure-GPU CUDA-graph bottleneck audit for Newton ADMM and Proxy coupling."""

from __future__ import annotations

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSemiImplicit, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from coupling.benchmarks import _mem_mb, build_proxy_cloth_bed, build_proxy_vbd_mpm, run_scene


def build_dense_admm_contacts(grid_n: int, admm_iterations: int, *, checkerboard: bool = True):
    """Dense contact scene: particles start right on tray with checkerboard cross-owner PP contacts."""
    r = 0.025
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tray = builder.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()), mass=5.0, inertia=wp.mat33(np.eye(3) * 0.3))
    j = builder.add_joint_ball(parent=-1, child=tray, parent_xform=wp.transform_identity(), child_xform=wp.transform_identity())
    builder.add_articulation([j])

    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    spacing = 0.048  # < 2*r = 0.050 so neighbors are immediately in active PP contact!
    ext = 0.5 * grid_n * spacing + 0.1
    builder.add_shape_box(tray, xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.025), q=wp.quat_identity()), hx=ext, hy=ext, hz=0.025, cfg=cfg)

    pa, pb = [], []
    for ix in range(grid_n):
        x = (ix - 0.5 * (grid_n - 1)) * spacing
        for iy in range(grid_n):
            y = (iy - 0.5 * (grid_n - 1)) * spacing
            is_a = ((ix + iy) % 2 == 0) if checkerboard else (ix < grid_n // 2)
            pid = builder.add_particle(pos=(x, y, 0.023), vel=(0.0, 0.0, -0.5), mass=0.025, radius=r)
            (pa if is_a else pb).append(pid)

    builder.set_coloring([pa + pb])
    model = builder.finalize()
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0
    model.soft_contact_kf = 0.0
    model.soft_contact_mu = 0.0

    mem0 = _mem_mb(model.device)
    solver = SolverCoupledADMM(
        model=model,
        entries=[
            SolverCoupled.Entry("drop_a", lambda v: SolverXPBD(model=v, iterations=6), particles=pa),
            SolverCoupled.Entry("drop_b", lambda v: SolverXPBD(model=v, iterations=6), particles=pb),
            SolverCoupled.Entry("tray", lambda v: SolverSemiImplicit(model=v, enable_tri_contact=False), bodies=[tray], joints=[j]),
        ],
        coupling=SolverCoupledADMM.Config(
            iterations=admm_iterations,
            rho=45.0,
            gamma=0.001,
            baumgarte=0.1,
            contact_pairs=[
                SolverCoupledADMM.ContactPair("drop_a", "tray"),
                SolverCoupledADMM.ContactPair("drop_b", "tray"),
                SolverCoupledADMM.ContactPair("drop_a", "drop_b"),
            ],
        ),
    )
    vram_mb = max(0.0, _mem_mb(model.device) - mem0)
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    newton.eval_fk(model, model.joint_q, model.joint_qd, s1)
    pipe = newton.CollisionPipeline(model)
    return model, solver, s0, s1, model.control(), pipe.contacts(), vram_mb


def time_graph(fn, pairs=10):
    fn()
    fn()
    wp.synchronize()
    with wp.ScopedCapture() as cap:
        fn()
        fn()
    wp.synchronize()
    e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(e0)
    for _ in range(pairs):
        wp.capture_launch(cap.graph)
    wp.record_event(e1)
    wp.synchronize()
    return wp.get_event_elapsed_time(e0, e1) / (2 * pairs)


def main():
    wp.init()
    print("=== 1. PURE-GPU DENSE ADMM CONTACTS SCALING (Checkerboard RP + PP contacts) ===")
    for n in (12, 24, 36, 48):
        m1, sol1, s0, s1, ctrl, cts, vram1 = build_dense_admm_contacts(n, admm_iterations=1)
        state = [s0, s1]

        def step1():
            state[0].clear_forces()
            sol1.step(state[0], state[1], ctrl, cts, 1.0 / 120.0)
            state[0], state[1] = state[1], state[0]

        t1 = time_graph(step1, pairs=10)
        rp_cnt = sum(int(g.active_count.numpy()[0]) for g in sol1._admm_dynamic_rp_contact_groups)
        pp_cnt = sum(int(g.active_count.numpy()[0]) for g in sol1._admm_dynamic_pp_contact_groups)
        pp_cap = sum(g.capacity for g in sol1._admm_dynamic_pp_contact_groups)
        rp_cap = sum(g.capacity for g in sol1._admm_dynamic_rp_contact_groups)

        # Measure just refresh_collision_contact_groups in a CUDA graph!
        t_fill = time_graph(lambda: sol1._refresh_collision_contact_groups(state[0]), pairs=10)

        m12, sol12, s0b, s1b, ctrlb, ctsb, vram12 = build_dense_admm_contacts(n, admm_iterations=12)
        state12 = [s0b, s1b]

        def step12():
            state12[0].clear_forces()
            sol12.step(state12[0], state12[1], ctrlb, ctsb, 1.0 / 120.0)
            state12[0], state12[1] = state12[1], state12[0]

        t12 = time_graph(step12, pairs=10)
        per_iter = (t12 - t1) / 11.0
        fixed_overhead = t1 - per_iter
        print(
            f"n={n:2d} (N={n*n:4d}) | active RP={rp_cnt:4d}/{rp_cap:5d} PP={pp_cnt:5d}/{pp_cap:7d} | "
            f"vram={vram12:6.1f}MB | graph_i1={t1:6.3f}ms graph_i12={t12:6.3f}ms | "
            f"fill_only={t_fill:6.3f}ms ({100*t_fill/t12:4.1f}%) | per_iter={per_iter:5.3f}ms | fixed={fixed_overhead:5.3f}ms"
        )

    print("\n=== 2. HARSH PROXY COUPLING ACCURACY GAP (High Added-Mass Ratio: light cloth vs heavy bed) ===")
    ref = run_scene(build_proxy_cloth_bed(cloth_dim=14, bed_xy=5, bed_z=3, proxy_iterations=10, mass_scale=1.0, relaxation_mode="aitken", relaxation=0.5), steps=100)
    for iters, rmode, relax in [(1, "fixed", 1.0), (2, "fixed", 1.0), (2, "aitken", 0.5), (4, "aitken", 0.5)]:
        sc = build_proxy_cloth_bed(cloth_dim=14, bed_xy=5, bed_z=3, proxy_iterations=iters, mass_scale=1.0, relaxation_mode=rmode, relaxation=relax)
        res = run_scene(sc, steps=100, ref_positions=ref["positions"])
        print(f"proxy_cloth i={iters} {rmode:6s} relax={relax} | finite={res['finite']} rmse={res['pos_rmse']:.6f} min_z={res['min_z']:.4f}")

    print("\n=== 3. PROXY VBD-MPM DEEP IMPACT (80 steps) ===")
    ref_m = run_scene(build_proxy_vbd_mpm(proxy_iterations=6, voxel_size=0.10), steps=80)
    for iters in (1, 2, 3):
        sc = build_proxy_vbd_mpm(proxy_iterations=iters, voxel_size=0.10)
        res = run_scene(sc, steps=80, ref_positions=ref_m["positions"])
        print(f"proxy_vbd_mpm i={iters} | finite={res['finite']} rmse={res['pos_rmse']:.6f} min_z={res['min_z']:.4f}")


if __name__ == "__main__":
    main()
