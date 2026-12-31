"""Track B Auto-Research Experiments: Speculative Subspace Response KV Cache (Diagonal vs Secant vs Multi-Round)."""

from __future__ import annotations

import json
from pathlib import Path

import warp as wp
from newton.solvers.experimental.coupled import SolverCoupledADMM

from coupling.benchmarks import build_admm_cloth_attach, build_admm_contacts, run_scene
from coupling.ledger import log_result
from coupling.profiler import profile_coupled_solver
from coupling.subspace_kv_cache import SpeculativeSubspaceADMM

LEDGER = Path("results.tsv")


def bench_variants(scene_tag: str, builder_fn, ref_iters: int, base_iters: int, steps: int, variants: list[tuple[str, type, dict]]):
    print(f"\n=== {scene_tag} (ref={ref_iters} exact ADMM iters, base={base_iters} exact iters) ===")
    ref = run_scene(builder_fn(admm_iterations=ref_iters), steps=steps)

    base_acc = run_scene(builder_fn(admm_iterations=base_iters), steps=steps, ref_positions=ref["positions"])
    base_prof_sc = builder_fn(admm_iterations=base_iters)
    run_scene(base_prof_sc, steps=min(20, steps // 2))
    base_prof = profile_coupled_solver(base_prof_sc, warmup=3, steps=12, measure_graph=True)
    base_graph = base_prof["graph_step_ms"]
    print(
        f"  {'stock_i' + str(base_iters):28s} | graph={base_graph:6.3f}ms (1.00x) eager={base_prof['total_step_ms']:6.2f}ms "
        f"rmse={base_acc['pos_rmse']:.6f} inv={base_acc['invariant_err']:.5f} finite={base_acc['finite']}"
    )

    # Also test naive low-iter stock ADMM (same exact sub-solver budget = 2 or 3 calls!) as a fair control!
    for label, cls, kw in variants:
        iters = kw.pop("admm_iterations", base_iters)
        sc_acc = builder_fn(admm_iterations=iters, solver_cls=cls, solver_kwargs=kw if kw else None)
        acc = run_scene(sc_acc, steps=steps, ref_positions=ref["positions"])
        sc_prof = builder_fn(admm_iterations=iters, solver_cls=cls, solver_kwargs=kw if kw else None)
        run_scene(sc_prof, steps=min(20, steps // 2))
        prof = profile_coupled_solver(sc_prof, warmup=3, steps=12, measure_graph=True)
        gms = prof["graph_step_ms"]
        sp = base_graph / gms
        # Strict keep gate: faster than stock baseline AND finite AND accuracy comparable to baseline!
        ok_acc = acc["finite"] and acc["pos_rmse"] <= max(base_acc["pos_rmse"] * 3.0, 0.002) and acc["invariant_err"] <= max(base_acc["invariant_err"] * 1.5, 0.025)
        status = "keep" if (sp > 1.2 and ok_acc) else "discard"
        print(
            f"  {label:28s} | graph={gms:6.3f}ms ({sp:4.2f}x) eager={prof['total_step_ms']:6.2f}ms "
            f"rmse={acc['pos_rmse']:.6f} inv={acc['invariant_err']:.5f} finite={acc['finite']} -> {status.upper()}"
        )
        log_result(
            LEDGER,
            {
                "exp_id": f"B_{scene_tag}_{label}",
                "track": "B_subspace_kv",
                "scene": scene_tag,
                "variant": label,
                "eager_ms": f"{prof['total_step_ms']:.4f}",
                "graph_ms": f"{gms:.4f}",
                "coupling_ms": f"{prof['coupling_ms']:.4f}",
                "subsolver_ms": f"{prof['subsolver_ms']:.4f}",
                "speedup": f"{sp:.3f}",
                "vram_mb": f"{prof['vram_mb']:.2f}",
                "pos_rmse": f"{acc['pos_rmse']:.6f}",
                "invariant_err": f"{acc['invariant_err']:.6f}",
                "status": status,
                "notes": json.dumps({"base_graph_ms": round(base_graph, 4), "base_rmse": round(base_acc["pos_rmse"], 6)}),
            },
        )


def main():
    wp.init()

    # 1. ADMM contacts (n=28, 784 particles, 12-iter baseline vs 2-call and 3-call speculative KV)
    bench_variants(
        "admm_contacts_n28",
        lambda **kw: build_admm_contacts(grid_n=28, **kw),
        ref_iters=24,
        base_iters=12,
        steps=45,
        variants=[
            ("control_stock_i2", SolverCoupledADMM, {"admm_iterations": 2}),
            ("control_stock_i3", SolverCoupledADMM, {"admm_iterations": 3}),
            ("B1_diag_d10_v1", SpeculativeSubspaceADMM, {"draft_iters": 10, "verify_rounds": 1, "learn_secant": False}),
            ("B2_secant_d10_v1", SpeculativeSubspaceADMM, {"draft_iters": 10, "verify_rounds": 1, "learn_secant": True, "secant_alpha": 0.5}),
            ("B3_secant_d5_v2", SpeculativeSubspaceADMM, {"draft_iters": 5, "verify_rounds": 2, "learn_secant": True, "secant_alpha": 0.5}),
        ],
    )

    # 2. ADMM stiff cloth + rigid ball attachment (cloth_dim=28, 841 particles, 6-iter baseline)
    bench_variants(
        "admm_cloth_d28",
        lambda **kw: build_admm_cloth_attach(cloth_dim=28, **kw),
        ref_iters=16,
        base_iters=6,
        steps=80,
        variants=[
            ("control_stock_i2", SolverCoupledADMM, {"admm_iterations": 2}),
            ("control_stock_i3", SolverCoupledADMM, {"admm_iterations": 3}),
            ("B1_diag_d6_v1", SpeculativeSubspaceADMM, {"draft_iters": 6, "verify_rounds": 1, "learn_secant": False}),
            ("B2_secant_d6_v1", SpeculativeSubspaceADMM, {"draft_iters": 6, "verify_rounds": 1, "learn_secant": True, "secant_alpha": 0.5}),
            ("B2_secant_d10_v1", SpeculativeSubspaceADMM, {"draft_iters": 10, "verify_rounds": 1, "learn_secant": True, "secant_alpha": 0.5}),
            ("B3_secant_d4_v2", SpeculativeSubspaceADMM, {"draft_iters": 4, "verify_rounds": 2, "learn_secant": True, "secant_alpha": 0.5}),
        ],
    )


if __name__ == "__main__":
    main()
