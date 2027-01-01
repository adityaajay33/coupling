"""Benchmark standalone FastSolverCoupledADMM against unmodified upstream Newton."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import time

import newton
import newton.viewer
import numpy as np
import warp as wp
from newton.examples.multiphysics import example_admm_contact_solver as ex_admm_contact
from newton.examples.multiphysics import (
    example_mujoco_franka_vbd_cable_admm_solver as ex_franka,
)
from newton.solvers import SolverSemiImplicit, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from fast_admm import FastSolverCoupledADMM

newton.config.cache_dir_assets = os.environ.get(
    "NEWTON_CACHE_DIR_ASSETS", "/workspace/coupling/.newton_assets"
)


@contextlib.contextmanager
def _use_fast_admm(module, **config_overrides):
    """Swap SolverCoupledADMM -> FastSolverCoupledADMM inside an upstream Newton example module."""
    orig_solver = module.SolverCoupledADMM

    class _BoundFastADMM(FastSolverCoupledADMM):
        @staticmethod
        def Config(*args, **kwargs):
            kwargs.update(config_overrides)
            return FastSolverCoupledADMM.Config(*args, **kwargs)

    module.SolverCoupledADMM = _BoundFastADMM
    try:
        yield
    finally:
        module.SolverCoupledADMM = orig_solver


def _time_graph(graph, device, warmup: int = 2, iters: int = 10) -> float:
    with wp.ScopedDevice(device):
        for _ in range(warmup):
            wp.capture_launch(graph)
        wp.synchronize_device(device)
        e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
        wp.record_event(e0)
        for _ in range(iters):
            wp.capture_launch(graph)
        wp.record_event(e1)
        wp.synchronize_device(device)
    return float(wp.get_event_elapsed_time(e0, e1)) / iters


def run_franka(
    payload_kind: str,
    world_count: int,
    iters: int,
    use_fast: bool,
    draft_iters: int = 0,
) -> None:
    parser = ex_franka.Example.create_parser()
    args = parser.parse_args(
        [
            "--viewer",
            "null",
            "--payload-kind",
            payload_kind,
            "--world-count",
            str(world_count),
            "--admm-iterations",
            str(iters),
            "--rho",
            "200.0",
            "--gamma",
            "0.001",
            "--substeps",
            "16",
        ]
    )
    viewer = newton.viewer.ViewerNull()
    if use_fast:
        with _use_fast_admm(ex_franka, subspace_draft_iterations=draft_iters):
            ex = ex_franka.Example(viewer, args)
    else:
        ex = ex_franka.Example(viewer, args)

    total_frames = math.ceil(float(ex.key_times[-1]) * ex.fps)
    cz = float(ex_franka.PAYLOAD_CENTER[2])
    tx, ty = ex.place_target_xy
    mid_bodies = [
        ex.payload_bodies[
            w * ex.payload_body_count_per_world + ex.payload_mid_body_offset
        ]
        for w in range(world_count)
    ]
    lift_frame = round(float(ex.key_times[4]) * ex.fps)
    transport_frame = round(float(ex.key_times[5]) * ex.fps)
    lift_z = np.zeros(world_count)
    trans_z = np.zeros(world_count)
    trans_xy = np.full(world_count, 1e9)
    graph_times: list[float] = []

    t0 = time.perf_counter()
    for frame in range(total_frames):
        if lift_frame - 15 <= frame < lift_frame - 5 and ex.graph is not None:
            with wp.ScopedDevice(ex.device):
                ex.update_ik_targets()
                e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
                wp.record_event(e0)
                wp.capture_launch(ex.graph)
                wp.record_event(e1)
                wp.synchronize_device(ex.device)
                graph_times.append(float(wp.get_event_elapsed_time(e0, e1)))
                ex.sim_time += ex.frame_dt
        else:
            ex.step()
        if frame in (lift_frame, transport_frame):
            mid = ex.state_0.body_q.numpy()[mid_bodies, :3]
            if frame == lift_frame:
                lift_z = mid[:, 2] - cz
            if frame == transport_frame:
                trans_z = mid[:, 2] - cz
                trans_xy = np.hypot(mid[:, 0] - tx, mid[:, 1] - ty)
    wall = time.perf_counter() - t0
    mid_final = ex.state_0.body_q.numpy()[mid_bodies, :3]
    place_xy = np.hypot(mid_final[:, 0] - tx, mid_final[:, 1] - ty)
    place_z = np.abs(mid_final[:, 2] - cz)
    succ5 = 100.0 * float(
        np.mean(
            (lift_z >= 0.14)
            & (trans_z >= 0.14)
            & (trans_xy <= 0.08)
            & (place_xy <= 0.05)
            & (place_z <= 0.05)
        )
    )
    succ2 = 100.0 * float(
        np.mean(
            (lift_z >= 0.14)
            & (trans_z >= 0.14)
            & (trans_xy <= 0.08)
            & (place_xy <= 0.02)
            & (place_z <= 0.03)
        )
    )
    tag = f"fast_i{iters}_d{draft_iters}" if use_fast else f"stock_i{iters}"
    print(
        f"franka/{payload_kind}/w{world_count} {tag:14s}: "
        f"succ5={succ5:5.1f}% succ2={succ2:5.1f}% place_xy={float(np.mean(place_xy)):.3f}m "
        f"graph_ms={float(np.median(graph_times)):.2f} wall={wall:.1f}s"
    )


def run_contact() -> None:
    print("=== example_admm_contact_solver (120 frames, CUDA graph) ===")
    for label, iters, use_fast, draft in (
        ("stock_i12_def", 12, False, 0),
        ("stock_i2", 2, False, 0),
        ("fast_i2_d8", 2, True, 8),
    ):
        parser = ex_admm_contact.Example.create_parser()
        args = parser.parse_args(["--viewer", "null", "--admm-iterations", str(iters)])
        viewer = newton.viewer.ViewerNull()
        if use_fast:
            with _use_fast_admm(ex_admm_contact, subspace_draft_iterations=draft):
                ex = ex_admm_contact.Example(viewer, args)
        else:
            ex = ex_admm_contact.Example(viewer, args)
        min_gap = 1e9
        for _ in range(120):
            ex.step()
            pq = ex.state_0.particle_q.numpy()
            bq = ex.state_0.body_q.numpy()[ex.tray_body]
            top_z = float(bq[2])
            min_gap = min(min_gap, float(np.min(pq[:, 2] - ex.particle_radius) - top_z))
        graph_ms = (
            _time_graph(ex.graph, ex.model.device)
            if ex.graph is not None
            else float("nan")
        )
        print(f"  {label:14s}: min_gap={min_gap:+.4f}m graph_ms={graph_ms:.3f}")


def run_scaling() -> None:
    print(
        "=== RP + PP Contact Scaling (CUDA graph, 2 XPBD particle groups + SemiImplicit tray) ==="
    )
    for n_side in (24, 32, 48):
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
            hx=1.5,
            hy=1.5,
            hz=0.025,
            cfg=cfg,
        )
        pa, pb = [], []
        for ix in range(n_side):
            x = (ix - 0.5 * (n_side - 1)) * 0.032
            for iy in range(n_side):
                y = (iy - 0.5 * (n_side - 1)) * 0.032
                p = builder.add_particle(
                    pos=(x, y, 0.04), vel=(0.0, 0.0, -0.4), mass=0.01, radius=0.015
                )
                (pa if ix < n_side // 2 else pb).append(p)
        builder.set_coloring([pa + pb])
        model = builder.finalize(device="cuda:0")
        model.soft_contact_ke = 0.0
        model.soft_contact_kd = 0.0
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
        for label, cls, extra in (
            ("stock_cartesian", SolverCoupledADMM, {}),
            (
                "fast_hash_cap16",
                FastSolverCoupledADMM,
                {"contact_max_per_particle": 16},
            ),
        ):
            wp.synchronize_device("cuda:0")
            mem0 = wp.get_mempool_used_mem_current("cuda:0")
            solver = cls(
                model=model,
                entries=entries,
                coupling=cls.Config(
                    iterations=2,
                    rho=40.0,
                    gamma=0.001,
                    baumgarte=0.1,
                    contact_pairs=pairs,
                    **extra,
                ),
            )
            wp.synchronize_device("cuda:0")
            vram_mb = (wp.get_mempool_used_mem_current("cuda:0") - mem0) / (1024 * 1024)
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(4):
                s0.clear_forces()
                solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
                s0, s1 = s1, s0
            with wp.ScopedCapture(device="cuda:0") as cap:
                s0.clear_forces()
                solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
                s1.clear_forces()
                solver.step(s1, s0, ctrl, None, 1.0 / 120.0)
            step_ms = _time_graph(cap.graph, "cuda:0", warmup=3, iters=20) / 2.0
            pp_cap = solver._admm_dynamic_pp_contact_groups[0].capacity
            print(
                f"  N={len(pa) + len(pb):4d} {label:16s}: pp_cap={pp_cap:7d} vram_mb={vram_mb:7.2f} step_ms={step_ms:.3f}"
            )
            del solver, cap
            wp.synchronize_device("cuda:0")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["franka", "contact", "scaling"], required=True)
    p.add_argument(
        "--payload-kind", choices=["vbd-cable", "xpbd-chain"], default="vbd-cable"
    )
    p.add_argument("--world-count", type=int, default=1)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--draft", type=int, default=8)
    args = p.parse_args()
    if args.suite == "franka":
        run_franka(
            args.payload_kind,
            args.world_count,
            args.iters,
            args.fast,
            args.draft if args.fast else 0,
        )
    elif args.suite == "contact":
        run_contact()
    else:
        run_scaling()


if __name__ == "__main__":
    main()
