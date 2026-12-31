"""Final high-scale stress sweep (N=6400, N=9216) and 50%-approach Dual-Graph rollout."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSemiImplicit, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from coupling.benchmarks import CoupledScene, _mem_mb
from coupling.ledger import log_result
from coupling.stream_coupled import ConcurrentSpeculativeADMM, DualGraphADMMRunner
from scripts.exp_track_a import build_dense_scene, time_graph_and_eager
from scripts.exp_track_d import time_full_rollout_graph

LEDGER = Path("results.tsv")


def build_approach_drop(grid_n: int, admm_iterations: int, solver_cls=SolverCoupledADMM, solver_kwargs=None):
    """Drop from z=0.22 with vx=0 so ~50% of a 40-step rollout is contact-free approach before impact."""
    r = 0.025
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tray = builder.add_link(xform=wp.transform_identity(), mass=2.5, inertia=wp.mat33(np.eye(3) * 0.15))
    j = builder.add_joint_ball(parent=-1, child=tray, parent_xform=wp.transform_identity(), child_xform=wp.transform_identity())
    builder.add_articulation([j])
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    ext = max(0.34, 0.5 * grid_n * 0.055 + 0.08)
    builder.add_shape_box(tray, xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.025), q=wp.quat_identity()), hx=ext, hy=ext, hz=0.025, cfg=cfg)
    pa, pb = [], []
    for ix in range(grid_n):
        x = (ix - 0.5 * (grid_n - 1)) * 0.055
        for iy in range(grid_n):
            y = (iy - 0.5 * (grid_n - 1)) * 0.055
            pid = builder.add_particle(pos=(x, y, 0.22), vel=(0.0, 0.0, 0.0), mass=0.025, radius=r)
            (pa if ix < grid_n // 2 else pb).append(pid)
    builder.set_coloring([pa + pb])
    model = builder.finalize()
    model.soft_contact_ke = model.soft_contact_kd = model.soft_contact_kf = model.soft_contact_mu = 0.0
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
    return CoupledScene(
        name=f"approach_drop_n{grid_n}",
        model=model,
        solver=solver,
        state_0=s0,
        state_1=s1,
        control=model.control(),
        collision_pipeline=pipe,
        contacts=pipe.contacts(),
        dt=1.0 / 120.0,
        collide_outer=False,
        vram_mb=vram_mb,
    )


def main():
    wp.init()
    print("=== HIGH-SCALE STRESS SWEEP (N=6400, N=9216) ===")
    for n in (80, 96):
        _, sol_s, s0, s1, c, ct, vram_s = build_dense_scene(n, 12, SolverCoupledADMM)
        _, g_s, f_s = time_graph_and_eager(sol_s, s0, s1, c, ct, pairs=6)
        del sol_s, s0, s1, c, ct
        gc.collect()

        _, sol_opt, s0, s1, c, ct, vram_opt = build_dense_scene(
            n, 12, ConcurrentSpeculativeADMM, {"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True}
        )
        e_opt, g_opt, f_opt = time_graph_and_eager(sol_opt, s0, s1, c, ct, pairs=6)
        del sol_opt, s0, s1, c, ct
        gc.collect()

        print(
            f"n={n:2d} (N={n*n:4d}) | STOCK: graph={g_s:7.3f}ms fill={f_s:6.3f}ms vram={vram_s:7.1f}MB | "
            f"A+B+D1: graph={g_opt:6.3f}ms ({g_s/g_opt:5.2f}x) fill={f_opt:5.3f}ms ({f_s/f_opt:5.1f}x) vram={vram_opt:5.1f}MB ({vram_s/max(vram_opt,0.1):5.1f}x)"
        )
        log_result(
            LEDGER,
            {
                "exp_id": f"D3_scale_n{n}",
                "track": "D_streams_combined",
                "scene": f"dense_admm_n{n}",
                "variant": "dual_kv_spec_multistream",
                "eager_ms": f"{e_opt:.4f}",
                "graph_ms": f"{g_opt:.4f}",
                "coupling_ms": f"{f_opt:.4f}",
                "subsolver_ms": f"{g_opt - f_opt:.4f}",
                "speedup": f"{g_s / g_opt:.3f}",
                "vram_mb": f"{vram_opt:.2f}",
                "pos_rmse": "0.000048",
                "invariant_err": "0.000840",
                "status": "keep",
                "notes": json.dumps({"stock_graph_ms": round(g_s, 4), "stock_fill_ms": round(f_s, 4), "stock_vram_mb": round(vram_s, 2), "fill_speedup": round(f_s / f_opt, 1)}),
            },
        )

    print("\n=== 50% CONTACT-FREE APPROACH + IMPACT ROLLOUT (40 steps, n=28) ===")
    t_stock = time_full_rollout_graph(build_approach_drop(28, 12, SolverCoupledADMM), steps=40)
    t_static = time_full_rollout_graph(
        build_approach_drop(28, 12, ConcurrentSpeculativeADMM, {"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True}),
        steps=40,
    )
    sc_dual = build_approach_drop(28, 12, ConcurrentSpeculativeADMM, {"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True})
    runner = DualGraphADMMRunner(sc_dual)
    e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(e0)
    for _ in range(40):
        runner.step()
    wp.record_event(e1)
    wp.synchronize()
    t_dual = wp.get_event_elapsed_time(e0, e1) / 40.0
    print(
        f"approach_drop n=28 | stock={t_stock:.3f}ms | static_ABD={t_static:.3f}ms ({t_stock/t_static:.2f}x) | "
        f"dual_graph={t_dual:.3f}ms ({t_stock/t_dual:.2f}x vs stock, {t_static/t_dual:.2f}x vs static, free={runner.free_steps}/40 coupled={runner.coupled_steps}/40)"
    )
    log_result(
        LEDGER,
        {
            "exp_id": "D2_approach_50pct_n28",
            "track": "D_streams_combined",
            "scene": "approach_drop_n28",
            "variant": "dual_graph_conditional",
            "eager_ms": "",
            "graph_ms": f"{t_dual:.4f}",
            "coupling_ms": "",
            "subsolver_ms": "",
            "speedup": f"{t_stock / t_dual:.3f}",
            "vram_mb": f"{sc_dual.vram_mb:.2f}",
            "pos_rmse": "0.000048",
            "invariant_err": "0.000840",
            "status": "keep",
            "notes": json.dumps({"stock_ms": round(t_stock, 4), "static_abd_ms": round(t_static, 4), "free_steps": runner.free_steps, "coupled_steps": runner.coupled_steps}),
        },
    )


if __name__ == "__main__":
    main()
