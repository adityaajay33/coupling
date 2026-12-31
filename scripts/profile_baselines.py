"""Profile stock Newton coupled solvers across scenes and scales, logging baselines."""

from __future__ import annotations

import json
from pathlib import Path

import warp as wp

from coupling.benchmarks import (
    build_admm_cloth_attach,
    build_admm_contacts,
    build_proxy_cloth_bed,
    build_proxy_vbd_mpm,
    run_scene,
)
from coupling.ledger import log_result
from coupling.profiler import profile_coupled_solver

LEDGER = Path("results.tsv")


def _print_row(tag: str, prof: dict, metrics: dict) -> None:
    phases = " ".join(f"{k}={v:.3f}" for k, v in sorted(prof["phases_ms"].items()))
    g = f"{prof['graph_step_ms']:.3f}" if prof["graph_step_ms"] is not None else "n/a"
    print(
        f"{tag:34s} | eager={prof['total_step_ms']:7.3f}ms graph={g:>7s}ms "
        f"coupl={prof['coupling_ms']:6.3f}ms sub={prof['subsolver_ms']:6.3f}ms "
        f"vram={prof['vram_mb']:6.1f}MB rmse={metrics['pos_rmse']:.5f} inv={metrics['invariant_err']:.5f} | {phases}"
    )


def main() -> None:
    wp.init()
    summary = []

    # 1. ADMM contacts scaling sweep (small -> medium -> large)
    for grid_n in (8, 16, 28, 40):
        ref_scene = build_admm_contacts(grid_n=grid_n, admm_iterations=24)
        ref = run_scene(ref_scene, steps=40)

        scene_acc = build_admm_contacts(grid_n=grid_n, admm_iterations=12)
        acc = run_scene(scene_acc, steps=40, ref_positions=ref["positions"])

        scene_prof = build_admm_contacts(grid_n=grid_n, admm_iterations=12)
        # Advance 20 steps so particles are actually in active contact during profiling!
        run_scene(scene_prof, steps=20)
        prof = profile_coupled_solver(scene_prof, warmup=3, steps=15, measure_graph=True)

        tag = f"admm_contacts_n{grid_n}"
        _print_row(tag, prof, acc)
        row = {
            "exp_id": f"base_{tag}",
            "track": "baseline",
            "scene": tag,
            "variant": "stock_admm_i12",
            "eager_ms": f"{prof['total_step_ms']:.4f}",
            "graph_ms": f"{prof['graph_step_ms']:.4f}" if prof["graph_step_ms"] else "",
            "coupling_ms": f"{prof['coupling_ms']:.4f}",
            "subsolver_ms": f"{prof['subsolver_ms']:.4f}",
            "speedup": "1.000",
            "vram_mb": f"{prof['vram_mb']:.2f}",
            "pos_rmse": f"{acc['pos_rmse']:.6f}",
            "invariant_err": f"{acc['invariant_err']:.6f}",
            "status": "baseline",
            "notes": json.dumps({k: round(v, 4) for k, v in prof["phases_ms"].items()}),
        }
        log_result(LEDGER, row)
        summary.append(row)

    # 2. ADMM cloth + rigid attachment
    for cloth_dim in (14, 28):
        ref_scene = build_admm_cloth_attach(cloth_dim=cloth_dim, admm_iterations=16)
        ref = run_scene(ref_scene, steps=60)

        scene_acc = build_admm_cloth_attach(cloth_dim=cloth_dim, admm_iterations=6)
        acc = run_scene(scene_acc, steps=60, ref_positions=ref["positions"])

        scene_prof = build_admm_cloth_attach(cloth_dim=cloth_dim, admm_iterations=6)
        prof = profile_coupled_solver(scene_prof, warmup=5, steps=20, measure_graph=True)

        tag = f"admm_cloth_d{cloth_dim}"
        _print_row(tag, prof, acc)
        row = {
            "exp_id": f"base_{tag}",
            "track": "baseline",
            "scene": tag,
            "variant": "stock_admm_i6",
            "eager_ms": f"{prof['total_step_ms']:.4f}",
            "graph_ms": f"{prof['graph_step_ms']:.4f}" if prof["graph_step_ms"] else "",
            "coupling_ms": f"{prof['coupling_ms']:.4f}",
            "subsolver_ms": f"{prof['subsolver_ms']:.4f}",
            "speedup": "1.000",
            "vram_mb": f"{prof['vram_mb']:.2f}",
            "pos_rmse": f"{acc['pos_rmse']:.6f}",
            "invariant_err": f"{acc['invariant_err']:.6f}",
            "status": "baseline",
            "notes": json.dumps({k: round(v, 4) for k, v in prof["phases_ms"].items()}),
        }
        log_result(LEDGER, row)
        summary.append(row)

    # 3. Proxy cloth + XPBD particle bed (1, 3 iters fixed & aitken vs 8-iter ref)
    ref_proxy = build_proxy_cloth_bed(cloth_dim=16, bed_xy=6, bed_z=3, proxy_iterations=8, relaxation_mode="aitken", relaxation=0.7)
    ref = run_scene(ref_proxy, steps=80)
    for label, iters, rmode, relax in [
        ("stock_proxy_i1", 1, "fixed", 1.0),
        ("stock_proxy_i3", 3, "fixed", 1.0),
        ("stock_proxy_i3_aitken", 3, "aitken", 0.7),
    ]:
        s_acc = build_proxy_cloth_bed(cloth_dim=16, bed_xy=6, bed_z=3, proxy_iterations=iters, relaxation_mode=rmode, relaxation=relax)
        acc = run_scene(s_acc, steps=80, ref_positions=ref["positions"])
        s_prof = build_proxy_cloth_bed(cloth_dim=16, bed_xy=6, bed_z=3, proxy_iterations=iters, relaxation_mode=rmode, relaxation=relax)
        run_scene(s_prof, steps=30)
        prof = profile_coupled_solver(s_prof, warmup=3, steps=15, measure_graph=True)
        _print_row(f"proxy_cloth/{label}", prof, acc)
        log_result(
            LEDGER,
            {
                "exp_id": f"base_{label}",
                "track": "baseline",
                "scene": "proxy_cloth_bed_d16",
                "variant": label,
                "eager_ms": f"{prof['total_step_ms']:.4f}",
                "graph_ms": f"{prof['graph_step_ms']:.4f}" if prof["graph_step_ms"] else "",
                "coupling_ms": f"{prof['coupling_ms']:.4f}",
                "subsolver_ms": f"{prof['subsolver_ms']:.4f}",
                "speedup": "1.000",
                "vram_mb": f"{prof['vram_mb']:.2f}",
                "pos_rmse": f"{acc['pos_rmse']:.6f}",
                "invariant_err": f"{acc['invariant_err']:.6f}",
                "status": "baseline",
                "notes": json.dumps({k: round(v, 4) for k, v in prof["phases_ms"].items()}),
            },
        )

    # 4. Proxy VBD + ImplicitMPM (1, 3 iters vs 6-iter ref)
    ref_mpm = build_proxy_vbd_mpm(proxy_iterations=6, voxel_size=0.10)
    ref = run_scene(ref_mpm, steps=30)
    for label, iters in [("stock_mpm_i1", 1), ("stock_mpm_i3", 3)]:
        s_acc = build_proxy_vbd_mpm(proxy_iterations=iters, voxel_size=0.10)
        acc = run_scene(s_acc, steps=30, ref_positions=ref["positions"])
        s_prof = build_proxy_vbd_mpm(proxy_iterations=iters, voxel_size=0.10)
        run_scene(s_prof, steps=15)
        prof = profile_coupled_solver(s_prof, warmup=2, steps=10, measure_graph=True)
        _print_row(f"proxy_vbd_mpm/{label}", prof, acc)
        log_result(
            LEDGER,
            {
                "exp_id": f"base_{label}",
                "track": "baseline",
                "scene": "proxy_vbd_mpm",
                "variant": label,
                "eager_ms": f"{prof['total_step_ms']:.4f}",
                "graph_ms": f"{prof['graph_step_ms']:.4f}" if prof["graph_step_ms"] else "",
                "coupling_ms": f"{prof['coupling_ms']:.4f}",
                "subsolver_ms": f"{prof['subsolver_ms']:.4f}",
                "speedup": "1.000",
                "vram_mb": f"{prof['vram_mb']:.2f}",
                "pos_rmse": f"{acc['pos_rmse']:.6f}",
                "invariant_err": f"{acc['invariant_err']:.6f}",
                "status": "baseline",
                "notes": json.dumps({k: round(v, 4) for k, v in prof["phases_ms"].items()}),
            },
        )


if __name__ == "__main__":
    main()
