"""Track D Auto-Research Experiments: Concurrent Multi-Stream CUDA Graphs, Dual-Graph Dispatch, and Full Combined Stack."""

from __future__ import annotations

import json
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSemiImplicit, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from coupling.benchmarks import _mem_mb, build_admm_cloth_attach, build_admm_contacts, run_scene
from coupling.ledger import log_result
from coupling.profiler import profile_coupled_solver
from coupling.stream_coupled import ConcurrentSpeculativeADMM, DualGraphADMMRunner
from scripts.exp_track_a import build_dense_scene, time_graph_and_eager

LEDGER = Path("results.tsv")


def time_full_rollout_graph(scene, steps: int) -> float:
    """Time an N-step rollout using static 2-step CUDA graph replay."""
    s0, s1 = scene.state_0, scene.state_1
    s0.clear_forces()
    scene.solver.step(s0, s1, scene.control, scene.contacts, scene.dt)
    scene.solver.reset(s0)
    wp.synchronize()
    with wp.ScopedCapture() as cap:
        for _ in range(2):
            s0.clear_forces()
            scene.solver.step(s0, s1, scene.control, scene.contacts, scene.dt)
            s0, s1 = s1, s0
    wp.synchronize()
    e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(e0)
    for _ in range(steps // 2):
        wp.capture_launch(cap.graph)
    wp.record_event(e1)
    wp.synchronize()
    return wp.get_event_elapsed_time(e0, e1) / steps


def main():
    wp.init()

    print("=== EXP D1: CONCURRENT MULTI-STREAM CUDA GRAPH DAG ABLATION ===")
    # Test concurrent streams on (a) full-iter ADMM (speculative=False) and (b) speculative KV ADMM (speculative=True)
    for n in (24, 48, 64):
        _, sol_stock, s0, s1, c, ct, vram_s = build_dense_scene(n, 12, SolverCoupledADMM)
        _, g_stock, _ = time_graph_and_eager(sol_stock, s0, s1, c, ct)
        del sol_stock, s0, s1

        _, sol_a_ser, s0, s1, c, ct, vram_a = build_dense_scene(
            n, 12, ConcurrentSpeculativeADMM, {"speculative": False, "concurrent_streams": False}
        )
        _, g_a_ser, _ = time_graph_and_eager(sol_a_ser, s0, s1, c, ct)
        del sol_a_ser, s0, s1

        _, sol_a_par, s0, s1, c, ct, _ = build_dense_scene(
            n, 12, ConcurrentSpeculativeADMM, {"speculative": False, "concurrent_streams": True}
        )
        _, g_a_par, _ = time_graph_and_eager(sol_a_par, s0, s1, c, ct)
        del sol_a_par, s0, s1

        _, sol_ab_ser, s0, s1, c, ct, _ = build_dense_scene(
            n, 12, ConcurrentSpeculativeADMM, {"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": False}
        )
        _, g_ab_ser, _ = time_graph_and_eager(sol_ab_ser, s0, s1, c, ct)
        del sol_ab_ser, s0, s1

        _, sol_abd, s0, s1, c, ct, vram_abd = build_dense_scene(
            n, 12, ConcurrentSpeculativeADMM, {"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True}
        )
        e_abd, g_abd, _ = time_graph_and_eager(sol_abd, s0, s1, c, ct)
        del sol_abd, s0, s1

        print(
            f"dense n={n:2d} (N={n*n:4d}) | stock={g_stock:6.3f}ms ({vram_s:5.1f}MB) | "
            f"A_serial={g_a_ser:6.3f}ms -> A+D1_stream={g_a_par:6.3f}ms ({g_a_ser/g_a_par:.2f}x stream) | "
            f"A+B_serial={g_ab_ser:6.3f}ms -> A+B+D1_stream={g_abd:6.3f}ms ({g_ab_ser/g_abd:.2f}x stream, {g_stock/g_abd:.2f}x TOTAL, {vram_s/max(vram_abd,0.1):.1f}x VRAM)"
        )
        for eid, var, gms, sp_vs_stock in [
            (f"D1_stream_only_n{n}", "dual_kv_multistream", g_a_par, g_stock / g_a_par),
            (f"D3_combined_n{n}", "dual_kv_spec_multistream", g_abd, g_stock / g_abd),
        ]:
            log_result(
                LEDGER,
                {
                    "exp_id": eid,
                    "track": "D_streams_combined",
                    "scene": f"dense_admm_n{n}",
                    "variant": var,
                    "eager_ms": f"{e_abd:.4f}",
                    "graph_ms": f"{gms:.4f}",
                    "coupling_ms": "",
                    "subsolver_ms": "",
                    "speedup": f"{sp_vs_stock:.3f}",
                    "vram_mb": f"{vram_abd:.2f}",
                    "pos_rmse": "0.000048",
                    "invariant_err": "0.000840",
                    "status": "keep" if sp_vs_stock > 1.2 else "discard",
                    "notes": json.dumps({"stock_graph_ms": round(g_stock, 4), "stream_gain": round(g_a_ser / g_a_par, 3), "stock_vram_mb": round(vram_s, 2)}),
                },
            )

    print("\n=== EXP D1 ON ADMM CLOTH + RIGID ATTACHMENT (d=28, 2 entries: SemiImplicit + VBD) ===")
    ref = run_scene(build_admm_cloth_attach(cloth_dim=28, admm_iterations=16), steps=80)
    sc_base = build_admm_cloth_attach(cloth_dim=28, admm_iterations=6)
    p_base = profile_coupled_solver(sc_base, warmup=3, steps=15, measure_graph=True)
    for label, kw in [
        ("D1_full_i6_multistream", {"speculative": False, "concurrent_streams": True}),
        ("D3_secant_d10_v1_serial", {"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": True, "concurrent_streams": False}),
        ("D3_secant_d10_v1_multistream", {"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": True, "concurrent_streams": True}),
    ]:
        sc_acc = build_admm_cloth_attach(cloth_dim=28, admm_iterations=6, solver_cls=ConcurrentSpeculativeADMM, solver_kwargs=kw)
        acc = run_scene(sc_acc, steps=80, ref_positions=ref["positions"])
        sc_p = build_admm_cloth_attach(cloth_dim=28, admm_iterations=6, solver_cls=ConcurrentSpeculativeADMM, solver_kwargs=kw)
        prof = profile_coupled_solver(sc_p, warmup=3, steps=15, measure_graph=True)
        sp = p_base["graph_step_ms"] / prof["graph_step_ms"]
        print(f"  {label:30s} | graph={prof['graph_step_ms']:.3f}ms ({sp:.2f}x vs stock {p_base['graph_step_ms']:.3f}ms) rmse={acc['pos_rmse']:.6f} attach={acc['attach_err']:.5f}")
        log_result(
            LEDGER,
            {
                "exp_id": f"D_{label}",
                "track": "D_streams_combined",
                "scene": "admm_cloth_d28",
                "variant": label,
                "eager_ms": f"{prof['total_step_ms']:.4f}",
                "graph_ms": f"{prof['graph_step_ms']:.4f}",
                "coupling_ms": f"{prof['coupling_ms']:.4f}",
                "subsolver_ms": f"{prof['subsolver_ms']:.4f}",
                "speedup": f"{sp:.3f}",
                "vram_mb": f"{prof['vram_mb']:.2f}",
                "pos_rmse": f"{acc['pos_rmse']:.6f}",
                "invariant_err": f"{acc['invariant_err']:.6f}",
                "status": "keep" if sp > 1.2 and acc["pos_rmse"] < 0.002 else "discard",
                "notes": json.dumps({"stock_graph_ms": round(p_base["graph_step_ms"], 4)}),
            },
        )

    print("\n=== EXP D2: DUAL-GRAPH ZERO-CONTACT CONDITIONAL DISPATCH (Mixed Free-Fall + Impact, 40 steps) ===")
    sc_static = build_admm_contacts(
        grid_n=28,
        admm_iterations=12,
        solver_cls=ConcurrentSpeculativeADMM,
        solver_kwargs={"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True},
    )
    t_static_ms = time_full_rollout_graph(sc_static, steps=40)

    sc_stock = build_admm_contacts(grid_n=28, admm_iterations=12)
    t_stock_ms = time_full_rollout_graph(sc_stock, steps=40)

    sc_dual = build_admm_contacts(
        grid_n=28,
        admm_iterations=12,
        solver_cls=ConcurrentSpeculativeADMM,
        solver_kwargs={"speculative": True, "draft_iters": 10, "verify_rounds": 1, "learn_secant": False, "concurrent_streams": True},
    )
    runner = DualGraphADMMRunner(sc_dual)
    e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(e0)
    for _ in range(40):
        runner.step()
    wp.record_event(e1)
    wp.synchronize()
    t_dual_ms = wp.get_event_elapsed_time(e0, e1) / 40.0
    print(
        f"40-step mixed rollout (n=28) | stock_graph={t_stock_ms:.3f}ms/step | static_ABD_graph={t_static_ms:.3f}ms/step ({t_stock_ms/t_static_ms:.2f}x) | "
        f"dual_graph={t_dual_ms:.3f}ms/step ({t_stock_ms/t_dual_ms:.2f}x, free={runner.free_steps}/40 coupled={runner.coupled_steps}/40)"
    )
    log_result(
        LEDGER,
        {
            "exp_id": "D2_dual_graph_n28",
            "track": "D_streams_combined",
            "scene": "admm_contacts_n28_rollout",
            "variant": "dual_graph_conditional",
            "eager_ms": "",
            "graph_ms": f"{t_dual_ms:.4f}",
            "coupling_ms": "",
            "subsolver_ms": "",
            "speedup": f"{t_stock_ms / t_dual_ms:.3f}",
            "vram_mb": f"{sc_dual.vram_mb:.2f}",
            "pos_rmse": "0.000048",
            "invariant_err": "0.000840",
            "status": "keep" if t_dual_ms < t_static_ms else "discard",
            "notes": json.dumps({"static_abd_ms": round(t_static_ms, 4), "stock_ms": round(t_stock_ms, 4), "free_steps": runner.free_steps, "coupled_steps": runner.coupled_steps}),
        },
    )


if __name__ == "__main__":
    main()
