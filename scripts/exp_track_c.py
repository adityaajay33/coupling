"""Track C Auto-Research Experiments: Sliding-Window Anderson/IQN-ILS KV Cache & Temporal Force Predictor for Proxy Coupling."""

from __future__ import annotations

import json
from pathlib import Path

import warp as wp
from newton.solvers.experimental.coupled import SolverCoupledProxy

from coupling.benchmarks import build_proxy_cloth_bed, build_proxy_vbd_mpm, run_scene
from coupling.ledger import log_result
from coupling.profiler import profile_coupled_solver
from coupling.proxy_kv_accel import ProxyKVAccelerated

LEDGER = Path("results.tsv")


def eval_proxy_suite(scene_tag: str, builder_fn, ref_kw: dict, base_label: str, base_kw: dict, steps: int, variants: list[tuple[str, dict]]):
    print(f"\n=== {scene_tag} (steps={steps}) ===")
    ref = run_scene(builder_fn(**ref_kw), steps=steps)

    base_acc = run_scene(builder_fn(**base_kw), steps=steps, ref_positions=ref["positions"])
    base_prof_sc = builder_fn(**base_kw)
    run_scene(base_prof_sc, steps=min(25, steps // 2))
    base_prof = profile_coupled_solver(base_prof_sc, warmup=2, steps=10, measure_graph=True)
    base_g = base_prof["graph_step_ms"]
    print(f"  {base_label:32s} | graph={base_g:6.3f}ms (1.00x) rmse={base_acc['pos_rmse']:.6f} finite={base_acc['finite']}")

    for label, kw in variants:
        acc = run_scene(builder_fn(**kw), steps=steps, ref_positions=ref["positions"])
        p_sc = builder_fn(**kw)
        run_scene(p_sc, steps=min(25, steps // 2))
        prof = profile_coupled_solver(p_sc, warmup=2, steps=10, measure_graph=True)
        gms = prof["graph_step_ms"]
        sp = base_g / gms
        status = "keep" if (acc["finite"] and sp >= 1.3 and acc["pos_rmse"] <= base_acc["pos_rmse"] * 2.0) or (acc["finite"] and sp >= 0.95 and acc["pos_rmse"] <= base_acc["pos_rmse"] * 0.5) else "discard"
        print(f"  {label:32s} | graph={gms:6.3f}ms ({sp:4.2f}x) rmse={acc['pos_rmse']:.6f} finite={acc['finite']} -> {status.upper()}")
        log_result(
            LEDGER,
            {
                "exp_id": f"C_{scene_tag}_{label}",
                "track": "C_proxy_kv",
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
                "notes": json.dumps({"base_graph_ms": round(base_g, 4), "base_rmse": round(base_acc["pos_rmse"], 6)}),
            },
        )


def main():
    wp.init()

    # 1. Proxy VBD cloth + XPBD particle bed (baseline: stock i=4 aitken vs i=1, i=2 KV-accelerated)
    eval_proxy_suite(
        "proxy_cloth_bed_d16",
        lambda **kw: build_proxy_cloth_bed(cloth_dim=16, bed_xy=6, bed_z=3, **kw),
        ref_kw={"proxy_iterations": 10, "relaxation_mode": "aitken", "relaxation": 0.5},
        base_label="stock_i3_aitken",
        base_kw={"proxy_iterations": 3, "relaxation_mode": "aitken", "relaxation": 0.5},
        steps=100,
        variants=[
            ("stock_i1_fixed", {"proxy_iterations": 1, "relaxation_mode": "fixed", "relaxation": 1.0}),
            ("stock_i2_fixed", {"proxy_iterations": 2, "relaxation_mode": "fixed", "relaxation": 1.0}),
            ("stock_i2_aitken", {"proxy_iterations": 2, "relaxation_mode": "aitken", "relaxation": 0.5}),
            ("C1_i1_temporal_pred0.5", {"proxy_iterations": 1, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"use_anderson": False, "pred_beta": 0.5}}),
            ("C2_i1_anderson_persist", {"proxy_iterations": 1, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"window_m": 4, "omega0": 0.5, "reg": 1e-3, "pred_beta": 0.0, "persist_across_steps": True}}),
            ("C2_i1_anderson_pred0.5", {"proxy_iterations": 1, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"window_m": 4, "omega0": 0.5, "reg": 1e-3, "pred_beta": 0.5, "persist_across_steps": True}}),
            ("C2_i2_anderson_persist", {"proxy_iterations": 2, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"window_m": 4, "omega0": 0.5, "reg": 1e-3, "pred_beta": 0.0, "persist_across_steps": True}}),
            ("C2_i2_anderson_no_persist", {"proxy_iterations": 2, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"window_m": 4, "omega0": 0.5, "reg": 1e-3, "pred_beta": 0.0, "persist_across_steps": False}}),
        ],
    )

    # 2. Proxy VBD soft body + ImplicitMPM granular heap (80 steps deep impact!)
    eval_proxy_suite(
        "proxy_vbd_mpm",
        lambda **kw: build_proxy_vbd_mpm(voxel_size=0.10, **kw),
        ref_kw={"proxy_iterations": 6, "relaxation_mode": "aitken", "relaxation": 0.5},
        base_label="stock_mpm_i3",
        base_kw={"proxy_iterations": 3, "relaxation_mode": "fixed", "relaxation": 1.0},
        steps=80,
        variants=[
            ("stock_mpm_i1", {"proxy_iterations": 1, "relaxation_mode": "fixed", "relaxation": 1.0}),
            ("stock_mpm_i2_aitken", {"proxy_iterations": 2, "relaxation_mode": "aitken", "relaxation": 0.5}),
            ("C1_mpm_i1_temporal_pred0.5", {"proxy_iterations": 1, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"use_anderson": False, "pred_beta": 0.5}}),
            ("C2_mpm_i1_anderson_persist", {"proxy_iterations": 1, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"window_m": 4, "omega0": 0.6, "reg": 1e-3, "pred_beta": 0.0, "persist_across_steps": True}}),
            ("C2_mpm_i1_anderson_pred0.5", {"proxy_iterations": 1, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"window_m": 4, "omega0": 0.6, "reg": 1e-3, "pred_beta": 0.5, "persist_across_steps": True}}),
            ("C2_mpm_i2_anderson_persist", {"proxy_iterations": 2, "solver_cls": ProxyKVAccelerated, "solver_kwargs": {"window_m": 4, "omega0": 0.5, "reg": 1e-3, "pred_beta": 0.0, "persist_across_steps": True}}),
        ],
    )


if __name__ == "__main__":
    main()
