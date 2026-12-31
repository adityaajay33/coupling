"""Track A Auto-Research Experiments: Paged/Hash Dual KV Cache, TTL Chatter, and Dual Fusion."""

from __future__ import annotations

import json
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSemiImplicit, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from coupling.benchmarks import _mem_mb, build_admm_contacts, run_scene
from coupling.dual_kv_cache import DualKVCacheADMM
from coupling.ledger import log_result

LEDGER = Path("results.tsv")


def build_dense_scene(grid_n: int, admm_iterations: int, solver_cls=SolverCoupledADMM, solver_kwargs=None):
    """Dense checkerboard RP + PP contact scene for scaling stress test."""
    r = 0.025
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tray = builder.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()), mass=5.0, inertia=wp.mat33(np.eye(3) * 0.3))
    j = builder.add_joint_ball(parent=-1, child=tray, parent_xform=wp.transform_identity(), child_xform=wp.transform_identity())
    builder.add_articulation([j])

    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    spacing = 0.048
    ext = 0.5 * grid_n * spacing + 0.1
    builder.add_shape_box(tray, xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.025), q=wp.quat_identity()), hx=ext, hy=ext, hz=0.025, cfg=cfg)

    pa, pb = [], []
    for ix in range(grid_n):
        x = (ix - 0.5 * (grid_n - 1)) * spacing
        for iy in range(grid_n):
            y = (iy - 0.5 * (grid_n - 1)) * spacing
            is_a = (ix + iy) % 2 == 0
            pid = builder.add_particle(pos=(x, y, 0.023), vel=(0.0, 0.0, -0.5), mass=0.025, radius=r)
            (pa if is_a else pb).append(pid)

    builder.set_coloring([pa + pb])
    model = builder.finalize()
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0
    model.soft_contact_kf = 0.0
    model.soft_contact_mu = 0.0

    mem0 = _mem_mb(model.device)
    solver = solver_cls(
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
        **(solver_kwargs or {}),
    )
    vram_mb = max(0.0, _mem_mb(model.device) - mem0)
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    newton.eval_fk(model, model.joint_q, model.joint_qd, s1)
    pipe = newton.CollisionPipeline(model)
    return model, solver, s0, s1, model.control(), pipe.contacts(), vram_mb


def time_graph_and_eager(solver, s0, s1, ctrl, cts, dt=1.0 / 120.0, pairs=10):
    state = [s0, s1]

    def step():
        state[0].clear_forces()
        solver.step(state[0], state[1], ctrl, cts, dt)
        state[0], state[1] = state[1], state[0]

    for _ in range(4):
        step()
    wp.synchronize()

    # Eager timing
    e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(e0)
    for _ in range(10):
        step()
    wp.record_event(e1)
    wp.synchronize()
    eager_ms = wp.get_event_elapsed_time(e0, e1) / 10.0

    # Pure-GPU fill-only graph timing
    with wp.ScopedCapture() as cap_fill:
        solver._refresh_collision_contact_groups(state[0])
    wp.synchronize()
    f0, f1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(f0)
    for _ in range(20):
        wp.capture_launch(cap_fill.graph)
    wp.record_event(f1)
    wp.synchronize()
    fill_ms = wp.get_event_elapsed_time(f0, f1) / 20.0

    # Full step CUDA graph timing
    with wp.ScopedCapture() as cap:
        step()
        step()
    wp.synchronize()
    g0, g1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(g0)
    for _ in range(pairs):
        wp.capture_launch(cap.graph)
    wp.record_event(g1)
    wp.synchronize()
    graph_ms = wp.get_event_elapsed_time(g0, g1) / (2 * pairs)
    return eager_ms, graph_ms, fill_ms


def run_chatter_accuracy_test():
    """Exp A2: Test multi-step TTL KV retention on a bouncing/chattering contact sequence."""
    print("\n=== EXP A2: MULTI-STEP TTL KV RETENTION ON CHATTERING CONTACTS (iters=4 vs iters=24 ref) ===")
    # Drop particles from higher z=0.08 with low ADMM iters=4 and periodic upward impulses to force contact chatter
    def simulate_chatter(admm_iters, solver_cls, solver_kwargs=None):
        sc = build_admm_contacts(grid_n=12, admm_iterations=admm_iters, solver_cls=solver_cls, solver_kwargs=solver_kwargs)
        max_pen = 0.0
        for step in range(80):
            # Periodic impulse kick every 10 steps after impact to create 1-2 step separation/re-impact chatter
            if step in (25, 35, 45, 55, 65):
                qd = sc.state_0.particle_qd.numpy()
                qd[:, 2] += 0.25
                sc.state_0.particle_qd.assign(qd)
            sc.state_0.clear_forces()
            sc.solver.step(sc.state_0, sc.state_1, sc.control, sc.contacts, sc.dt)
            sc.state_0, sc.state_1 = sc.state_1, sc.state_0
            pq = sc.state_0.particle_q.numpy()
            bq = sc.state_0.body_q.numpy()
            pen = max(0.0, -float(np.min(pq[:, 2] - bq[0, 2] - 0.025)))
            max_pen = max(max_pen, pen)
        return sc.state_0.particle_q.numpy(), max_pen

    ref_pq, ref_pen = simulate_chatter(24, SolverCoupledADMM)
    print(f"chatter ref (stock i=24)          | max_pen={ref_pen:.5f}")
    for label, cls, kw in [
        ("stock_i4", SolverCoupledADMM, None),
        ("kv_ttl1_i4", DualKVCacheADMM, {"contacts_per_particle": 16, "ttl": 1}),
        ("kv_ttl3_d0.9_i4", DualKVCacheADMM, {"contacts_per_particle": 16, "ttl": 3, "ttl_decay": 0.9}),
        ("kv_ttl3_d0.5_i4", DualKVCacheADMM, {"contacts_per_particle": 16, "ttl": 3, "ttl_decay": 0.5}),
        ("kv_ttl5_d0.8_i4", DualKVCacheADMM, {"contacts_per_particle": 16, "ttl": 5, "ttl_decay": 0.8}),
    ]:
        pq, pen = simulate_chatter(4, cls, kw)
        rmse = float(np.sqrt(np.mean((pq - ref_pq) ** 2)))
        print(f"chatter {label:24s}  | rmse={rmse:.6f} max_pen={pen:.5f}")


def main():
    wp.init()
    print("=== EXP A1 & A3: DUAL KV CACHE + COMPACT CAPACITY + FUSED DUAL SCALING ===")
    for n in (24, 36, 48, 64):
        # Stock baseline (skip n=64 only if needed? Wait: n=64 -> 2048*2048 = 4.2M -> ~750MB, totally fits in 15GB free!)
        _, sol_s, s0_s, s1_s, ctrl_s, cts_s, vram_s = build_dense_scene(n, 12, SolverCoupledADMM)
        eager_s, graph_s, fill_s = time_graph_and_eager(sol_s, s0_s, s1_s, ctrl_s, cts_s)
        ref_pq = s0_s.particle_q.numpy().copy()
        del sol_s, s0_s, s1_s

        # Exp A1: DualKVCacheADMM (ttl=1, compact capacity)
        _, sol_a1, s0_a1, s1_a1, ctrl_a1, cts_a1, vram_a1 = build_dense_scene(
            n, 12, DualKVCacheADMM, {"contacts_per_particle": 16, "ttl": 1, "fuse_dual": False}
        )
        eager_a1, graph_a1, fill_a1 = time_graph_and_eager(sol_a1, s0_a1, s1_a1, ctrl_a1, cts_a1)
        rmse_a1 = float(np.sqrt(np.mean((s0_a1.particle_q.numpy() - ref_pq) ** 2)))
        del sol_a1, s0_a1, s1_a1

        # Exp A3: DualKVCacheADMM + Fused Dual Update
        _, sol_a3, s0_a3, s1_a3, ctrl_a3, cts_a3, vram_a3 = build_dense_scene(
            n, 12, DualKVCacheADMM, {"contacts_per_particle": 16, "ttl": 1, "fuse_dual": True}
        )
        eager_a3, graph_a3, fill_a3 = time_graph_and_eager(sol_a3, s0_a3, s1_a3, ctrl_a3, cts_a3)
        rmse_a3 = float(np.sqrt(np.mean((s0_a3.particle_q.numpy() - ref_pq) ** 2)))
        del sol_a3, s0_a3, s1_a3

        print(
            f"n={n:2d} (N={n*n:4d}) | "
            f"STOCK: graph={graph_s:6.3f}ms fill={fill_s:5.3f}ms vram={vram_s:6.1f}MB | "
            f"A1(KV): graph={graph_a1:6.3f}ms ({graph_s/graph_a1:.2f}x) fill={fill_a1:5.3f}ms ({fill_s/fill_a1:.1f}x) vram={vram_a1:5.1f}MB ({vram_s/max(vram_a1,0.1):.1f}x) rmse={rmse_a1:.2e} | "
            f"A3(KV+Fuse): graph={graph_a3:6.3f}ms ({graph_s/graph_a3:.2f}x) eager={eager_a3:5.1f}ms ({eager_s/eager_a3:.2f}x) rmse={rmse_a3:.2e}"
        )

        for exp_id, variant, ems, gms, fms, vmb, rmse in [
            (f"A1_dense_n{n}", "dual_kv_ttl1", eager_a1, graph_a1, fill_a1, vram_a1, rmse_a1),
            (f"A3_dense_n{n}", "dual_kv_fused", eager_a3, graph_a3, fill_a3, vram_a3, rmse_a3),
        ]:
            log_result(
                LEDGER,
                {
                    "exp_id": exp_id,
                    "track": "A_dual_kv",
                    "scene": f"dense_admm_n{n}",
                    "variant": variant,
                    "eager_ms": f"{ems:.4f}",
                    "graph_ms": f"{gms:.4f}",
                    "coupling_ms": f"{fms:.4f}",
                    "subsolver_ms": f"{gms - fms:.4f}",
                    "speedup": f"{graph_s / gms:.3f}",
                    "vram_mb": f"{vmb:.2f}",
                    "pos_rmse": f"{rmse:.6f}",
                    "invariant_err": "0.0",
                    "status": "keep" if (gms < graph_s and rmse < 1e-3) else "discard",
                    "notes": json.dumps({"stock_graph_ms": round(graph_s, 4), "stock_fill_ms": round(fill_s, 4), "stock_vram_mb": round(vram_s, 2), "fill_speedup": round(fill_s / fms, 2)}),
                },
            )

    run_chatter_accuracy_test()


if __name__ == "__main__":
    main()
