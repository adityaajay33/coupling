"""Benchmark minimal Injection 1 + Injection 2 patch on Newton's real multiphysics tasks."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import time

import numpy as np
import warp as wp
import newton
import newton.examples
import newton.viewer
from newton.examples.multiphysics import (
    example_admm_contact_solver as ex_admm_contact,
    example_mujoco_franka_vbd_cable_admm_solver as ex_franka,
    example_mujoco_vbd_admm_solver as ex_mjc_vbd,
)
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

newton.config.cache_dir_assets = os.environ.get("NEWTON_CACHE_DIR_ASSETS", "/workspace/coupling/.newton_assets")


@contextlib.contextmanager
def _patch_admm_config(**overrides):
    """Temporarily inject SolverCoupledADMM.Config kw_only fields into an upstream Example."""
    orig_cls = SolverCoupledADMM.Config

    def _wrapped_config(*args, **kwargs):
        kwargs.update(overrides)
        return orig_cls(*args, **kwargs)

    SolverCoupledADMM.Config = _wrapped_config
    try:
        yield
    finally:
        SolverCoupledADMM.Config = orig_cls


def _time_graph(graph, device, warmup: int = 2, iters: int = 10) -> float:
    with wp.ScopedDevice(device):
        for _ in range(warmup):
            wp.capture_launch(graph)
        wp.synchronize_device(device)
        e0 = wp.Event(enable_timing=True)
        e1 = wp.Event(enable_timing=True)
        wp.record_event(e0)
        for _ in range(iters):
            wp.capture_launch(graph)
        wp.record_event(e1)
        wp.synchronize_device(device)
    return float(wp.get_event_elapsed_time(e0, e1)) / iters


def _make_franka_args(payload_kind: str, world_count: int, admm_iters: int, rho: float = 200.0, gamma: float = 0.001, substeps: int = 16):
    parser = ex_franka.Example.create_parser()
    args = parser.parse_args(
        [
            "--viewer", "null",
            "--payload-kind", payload_kind,
            "--world-count", str(world_count),
            "--admm-iterations", str(admm_iters),
            "--rho", str(rho),
            "--gamma", str(gamma),
            "--substeps", str(substeps),
        ]
    )
    return args


def run_franka_case(
    label: str,
    payload_kind: str,
    world_count: int,
    admm_iters: int,
    draft_iters: int = 0,
    secant_alpha: float = 0.0,
    rho: float = 200.0,
    gamma: float = 0.001,
    substeps: int = 16,
    max_frames: int | None = None,
) -> dict:
    args = _make_franka_args(payload_kind, world_count, admm_iters, rho=rho, gamma=gamma, substeps=substeps)
    viewer = newton.viewer.ViewerNull()
    overrides = {
        "subspace_draft_iterations": draft_iters,
        "subspace_secant_alpha": secant_alpha,
    }
    with _patch_admm_config(**overrides):
        ex = ex_franka.Example(viewer, args)

    total_frames = int(math.ceil(float(ex.key_times[-1]) * ex.fps))
    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    cz = float(ex_franka.PAYLOAD_CENTER[2])
    tx, ty = ex.place_target_xy
    mid_bodies = [
        ex.payload_bodies[w * ex.payload_body_count_per_world + ex.payload_mid_body_offset]
        for w in range(world_count)
    ]

    # Measure steady-state frame graph time once before advancing (or during grasp contact!)
    lift_frame = int(round(float(ex.key_times[4]) * ex.fps))      # end of lift (3.25s, f=195)
    transport_frame = int(round(float(ex.key_times[5]) * ex.fps)) # end of transport (4.25s, f=255)

    peak_lift_z = np.full(world_count, -1e9, dtype=np.float64)
    lift_z_at_milestone = np.zeros(world_count, dtype=np.float64)
    transport_z = np.zeros(world_count, dtype=np.float64)
    transport_xy = np.full(world_count, 1e9, dtype=np.float64)
    contact_graph_times: list[float] = []
    finite_all = True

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
                contact_graph_times.append(float(wp.get_event_elapsed_time(e0, e1)))
                ex.sim_time += ex.frame_dt
        else:
            ex.step()
        if frame in (lift_frame, transport_frame, total_frames - 1) or (frame % 15 == 0):
            bq = ex.state_0.body_q.numpy()
            if not np.all(np.isfinite(bq)):
                finite_all = False
                break
            mid_pos = bq[mid_bodies, :3]
            peak_lift_z = np.maximum(peak_lift_z, mid_pos[:, 2] - cz)
            if frame == lift_frame:
                lift_z_at_milestone = mid_pos[:, 2] - cz
            if frame == transport_frame:
                transport_z = mid_pos[:, 2] - cz
                transport_xy = np.hypot(mid_pos[:, 0] - tx, mid_pos[:, 1] - ty)
    wall_s = time.perf_counter() - t0

    bq = ex.state_0.body_q.numpy()
    if not np.all(np.isfinite(bq)):
        finite_all = False
    mid_final = bq[mid_bodies, :3]
    place_xy_err = np.hypot(mid_final[:, 0] - tx, mid_final[:, 1] - ty)
    place_z_err = np.abs(mid_final[:, 2] - cz)

    test_ok = False
    if finite_all:
        try:
            ex.test_final()
            test_ok = True
        except AssertionError:
            test_ok = False

    # Strict pick-and-place task success criteria per world:
    # 1) finite & test_final ok
    # 2) lifted payload at least 0.14m (target 0.20m) at lift milestone
    # 3) held payload >= 0.14m high and within 0.08m of target xy at end of transport
    # 4) placed within 0.05m of target (0.4, 0.25) at end of episode
    lifted_ok = (lift_z_at_milestone >= 0.14) & finite_all
    transport_ok = (transport_z >= 0.14) & (transport_xy <= 0.08) & finite_all
    placed_5cm = (place_xy_err <= 0.05) & (place_z_err <= 0.05) & finite_all
    placed_2cm = (place_xy_err <= 0.02) & (place_z_err <= 0.03) & finite_all
    success_5cm = float(np.mean(lifted_ok & transport_ok & placed_5cm)) if test_ok else 0.0
    success_2cm = float(np.mean(lifted_ok & transport_ok & placed_2cm)) if test_ok else 0.0

    # Clean up GPU memory
    del ex
    wp.synchronize()

    return {
        "task": f"franka_{payload_kind}_w{world_count}_r{int(rho)}",
        "label": label,
        "admm_iters": admm_iters,
        "draft_iters": draft_iters,
        "secant_alpha": secant_alpha,
        "finite": finite_all,
        "test_final": test_ok,
        "lift_z_m": float(np.mean(lift_z_at_milestone)),
        "transport_z_m": float(np.mean(transport_z)),
        "transport_xy_m": float(np.mean(transport_xy)),
        "place_xy_m": float(np.mean(place_xy_err)),
        "success_5cm": success_5cm,
        "success_2cm": success_2cm,
        "graph_frame_ms": float(np.mean(contact_graph_times)) if contact_graph_times else float("nan"),
        "wall_s": wall_s,
    }


def run_mujoco_vbd_suite():
    print("\n=== TASK 2: example_mujoco_vbd_admm_solver (MuJoCo + VBD cloth + pendulum, 120 frames) ===")
    configs = [
        ("stock_i16_ref", 16, 0, 0.0),
        ("stock_i1", 1, 0, 0.0),
        ("stock_i2_def", 2, 0, 0.0),
        ("stock_i4", 4, 0, 0.0),
        ("stock_i8", 8, 0, 0.0),
        ("draft_i2_d8_diag", 2, 8, 0.0),
        ("draft_i2_d8_sec", 2, 8, 0.5),
        ("draft_i3_d8_sec", 3, 8, 0.5),
    ]
    ref_b = ref_p = None
    rows = []
    for label, iters, draft, alpha in configs:
        parser = ex_mjc_vbd.Example.create_parser()
        args = parser.parse_args(["--viewer", "null"])
        viewer = newton.viewer.ViewerNull()
        with _patch_admm_config(iterations=iters, subspace_draft_iterations=draft, subspace_secant_alpha=alpha):
            ex = ex_mjc_vbd.Example(viewer, args)
        for _ in range(120):
            ex.step()
        gms = _time_graph(ex.graph, ex.model.device, warmup=2, iters=10) if ex.graph is not None else float("nan")
        bq = ex.state_0.body_q.numpy().copy()
        pq = ex.state_0.particle_q.numpy().copy()
        cloth_gap = float(np.linalg.norm(bq[ex.ball_body, :3] - pq[ex.center_particle]))
        pend_gap = float(np.linalg.norm(bq[ex.payload_body, :3] - bq[ex.pendulum_body, :3]))
        ok = True
        try:
            ex.test_final()
        except AssertionError:
            ok = False
        if ref_b is None:
            ref_b, ref_p = bq, pq
        rmse = float(np.sqrt(np.mean((pq - ref_p) ** 2))) + float(np.sqrt(np.mean((bq[:, :3] - ref_b[:, :3]) ** 2)))
        row = dict(label=label, iters=iters, draft=draft, alpha=alpha, ok=ok, cloth_gap=cloth_gap, pend_gap=pend_gap, rmse=rmse, graph_ms=gms)
        rows.append(row)
        print(f"  {label:18s} ok={str(ok):5s} rmse={rmse:.5f} cloth_gap={cloth_gap:.4f} pend_gap={pend_gap:.4f} graph_ms={gms:.3f}")
        del ex
    return rows


def run_admm_contact_suite():
    print("\n=== TASK 3: example_admm_contact_solver (XPBD 2-group pad -> ball-jointed tray, 120 frames) ===")
    configs = [
        ("stock_i12_def", 12, 0, 0.0),
        ("stock_i2", 2, 0, 0.0),
        ("stock_i4", 4, 0, 0.0),
        ("draft_i2_d8_diag", 2, 8, 0.0),
        ("draft_i2_d8_sec", 2, 8, 0.5),
    ]
    ref_p = ref_b = None
    rows = []
    for label, iters, draft, alpha in configs:
        parser = ex_admm_contact.Example.create_parser()
        args = parser.parse_args(["--viewer", "null", "--test", "--admm-iterations", str(iters)])
        viewer = newton.viewer.ViewerNull()
        with _patch_admm_config(subspace_draft_iterations=draft, subspace_secant_alpha=alpha):
            ex = ex_admm_contact.Example(viewer, args)
        for _ in range(120):
            ex.step()
        gms = _time_graph(ex.graph, ex.model.device, warmup=2, iters=10) if ex.graph is not None else float("nan")
        pq = ex.state_0.particle_q.numpy().copy()
        bq = ex.state_0.body_q.numpy().copy()
        final_gap = ex._min_contact_gap(pq)
        ok = True
        try:
            ex.test_final()
        except AssertionError:
            ok = False
        if ref_p is None:
            ref_p, ref_b = pq, bq
        rmse = float(np.sqrt(np.mean((pq - ref_p) ** 2)))
        row = dict(
            label=label, iters=iters, draft=draft, alpha=alpha, ok=ok,
            min_gap=ex.min_observed_gap, final_gap=final_gap, tray_err=ex.max_tray_origin_error,
            rmse=rmse, graph_ms=gms,
        )
        rows.append(row)
        print(
            f"  {label:18s} ok={str(ok):5s} min_gap={ex.min_observed_gap:+.4f} final_gap={final_gap:+.4f} "
            f"tray_err={ex.max_tray_origin_error:.4f} rmse={rmse:.5f} graph_ms={gms:.3f}"
        )
        del ex
    return rows


def run_rigid_soft_gripper_suite():
    """Task 4: MuJoCo 2-finger prismatic gripper squeezes & lifts a VBD soft deformable block via ADMM RP contacts."""
    print("\n=== TASK 4: MuJoCo 2-Finger Gripper + VBD Soft Block Lift (ADMM RP contacts, gravity=-9.81) ===")
    configs = [
        ("stock_i16_ref", 16, 0, 0.0),
        ("stock_i1", 1, 0, 0.0),
        ("stock_i2", 2, 0, 0.0),
        ("stock_i4", 4, 0, 0.0),
        ("stock_i8", 8, 0, 0.0),
        ("draft_i2_d8_diag", 2, 8, 0.0),
        ("draft_i2_d8_sec", 2, 8, 0.5),
        ("draft_i3_d8_sec", 3, 8, 0.5),
    ]
    ref_p = None
    rows = []
    for label, iters, draft, alpha in configs:
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverMuJoCo.register_custom_attributes(builder)
        SolverVBD.register_custom_attributes(builder)
        builder.add_ground_plane(height=0.0)
        builder.default_particle_radius = 0.012

        # Soft block resting on ground: width y in [-0.045, 0.045], z in [0.012, 0.102]
        size = 0.09
        cell = size / 3.0
        builder.add_soft_grid(
            pos=wp.vec3(-0.0225, -0.5 * size, 0.012),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=3,
            dim_z=3,
            cell_x=0.0225,
            cell_y=cell,
            cell_z=cell,
            density=250.0,
            k_mu=4.0e3,
            k_lambda=1.2e4,
            k_damp=0.2,
            particle_radius=0.012,
            label="soft_block",
        )

        # Prismatic lifting palm + two prismatic fingers (MuJoCo)
        cfg = newton.ModelBuilder.ShapeConfig(density=800.0, mu=1.2)
        palm = builder.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.16), q=wp.quat_identity()), label="palm")
        left = builder.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.10, 0.06), q=wp.quat_identity()), label="left_finger")
        right = builder.add_link(xform=wp.transform(p=wp.vec3(0.0, -0.10, 0.06), q=wp.quat_identity()), label="right_finger")
        builder.add_shape_box(palm, hx=0.03, hy=0.14, hz=0.015, cfg=cfg)
        builder.add_shape_box(left, hx=0.045, hy=0.025, hz=0.045, cfg=cfg)
        builder.add_shape_box(right, hx=0.045, hy=0.025, hz=0.045, cfg=cfg)

        j_lift = builder.add_joint_prismatic(
            parent=-1, child=palm, axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.16), q=wp.quat_identity()),
            child_xform=wp.transform_identity(),
            target_q=0.0, target_qd=0.0, target_ke=2.0e4, target_kd=500.0,
            limit_lower=-0.05, limit_upper=0.30, effort_limit=500.0,
        )
        j_left = builder.add_joint_prismatic(
            parent=palm, child=left, axis=wp.vec3(0.0, -1.0, 0.0),
            parent_xform=wp.transform(p=wp.vec3(0.0, 0.10, -0.10), q=wp.quat_identity()),
            child_xform=wp.transform_identity(),
            target_q=0.0, target_qd=0.0, target_ke=2.0e4, target_kd=400.0,
            limit_lower=0.0, limit_upper=0.06, effort_limit=500.0,
        )
        j_right = builder.add_joint_prismatic(
            parent=palm, child=right, axis=wp.vec3(0.0, 1.0, 0.0),
            parent_xform=wp.transform(p=wp.vec3(0.0, -0.10, -0.10), q=wp.quat_identity()),
            child_xform=wp.transform_identity(),
            target_q=0.0, target_qd=0.0, target_ke=2.0e4, target_kd=400.0,
            limit_lower=0.0, limit_upper=0.06, effort_limit=500.0,
        )
        builder.add_articulation([j_lift, j_left, j_right])
        builder.color()
        model = builder.finalize(device="cuda:0")
        model.soft_contact_ke = 0.0
        model.soft_contact_kd = 0.0
        model.soft_contact_kf = 0.0
        model.particle_mu = 1.2

        solver = SolverCoupledADMM(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    "mjc",
                    lambda v: SolverMuJoCo(model=v, solver="newton", integrator="implicitfast", iterations=10, use_mujoco_contacts=False, njmax=64, nconmax=32),
                    bodies=[palm, left, right],
                    joints=[j_lift, j_left, j_right],
                ),
                SolverCoupled.Entry(
                    "vbd",
                    lambda v: SolverVBD(model=v, iterations=6),
                    particles=list(range(model.particle_count)),
                ),
            ],
            coupling=SolverCoupledADMM.Config(
                iterations=iters,
                rho=120.0,
                gamma=0.01,
                baumgarte=0.2,
                subspace_draft_iterations=draft,
                subspace_secant_alpha=alpha,
                contact_max_per_particle=16,
                contact_pairs=[SolverCoupledADMM.ContactPair("mjc", "vbd")],
            ),
        )
        s0, s1, ctrl = model.state(), model.state(), model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        solver.prepare_contacts(contacts)
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        z0 = float(np.mean(s0.particle_q.numpy()[:, 2]))
        dt = 1.0 / (60.0 * 8)

        # Phase 1: 45 frames squeeze (0 -> 0.042m), Phase 2: 60 frames lift palm (0 -> 0.16m)
        tq_np = ctrl.joint_target_q.numpy().copy()
        idx_lift = int(model.joint_target_q_start.numpy()[j_lift])
        idx_l = int(model.joint_target_q_start.numpy()[j_left])
        idx_r = int(model.joint_target_q_start.numpy()[j_right])

        t0 = time.perf_counter()
        for frame in range(105):
            if frame < 45:
                grip = 0.042 * (frame + 1) / 45.0
                lift = 0.0
            else:
                grip = 0.042
                lift = 0.16 * min(1.0, (frame - 44) / 45.0)
            tq_np[idx_lift] = lift
            tq_np[idx_l] = grip
            tq_np[idx_r] = grip
            ctrl.joint_target_q.assign(tq_np)
            for _ in range(8):
                s0.clear_forces()
                collision_pipeline.collide(s0, contacts)
                solver.step(s0, s1, ctrl, contacts, dt)
                s0, s1 = s1, s0
        wp.synchronize_device("cuda:0")
        wall_ms = (time.perf_counter() - t0) * 1000.0 / 105.0
        pq = s0.particle_q.numpy().copy()
        finite = bool(np.all(np.isfinite(pq)))
        lift_z = float(np.mean(pq[:, 2]) - z0) if finite else float("nan")
        lifted = bool(finite and lift_z >= 0.10)
        if ref_p is None:
            ref_p = pq
        rmse = float(np.sqrt(np.mean((pq - ref_p) ** 2))) if finite else float("nan")
        rows.append(dict(label=label, lifted=lifted, lift_z=lift_z, rmse=rmse, frame_ms=wall_ms))
        print(f"  {label:18s} lifted={str(lifted):5s} lift_z={lift_z:+.4f}m rmse={rmse:.5f} frame_ms={wall_ms:.2f}")
        del solver, model
    return rows


def run_injection2_scaling_suite():
    """Task 5: Injection 2 VRAM & step-time scaling on real SolverCoupledADMM (RP + PP contacts)."""
    print("\n=== TASK 5: Injection 2 Bounded Capacity + GPU Hash Warm-Start Scaling (RP + PP) ===")
    from newton.solvers import SolverSemiImplicit, SolverXPBD

    for n_side in (24, 32, 48):
        n_part = n_side * n_side
        for label, max_per_p in (("stock_cartesian", None), ("inj2_bounded_hash", 16)):
            if label == "stock_cartesian" and n_side >= 48:
                # 1152 x 1152 = 1.33M PP slots -> still fits in 23GB, test it!
                pass
            b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            tray = b.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()), mass=5.0, inertia=wp.mat33(np.eye(3) * 0.1))
            j = b.add_joint_ball(parent=-1, child=tray)
            b.add_articulation([j])
            cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
            b.add_shape_box(tray, xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.025), q=wp.quat_identity()), hx=1.5, hy=1.5, hz=0.025, cfg=cfg)
            pa, pb = [], []
            for ix in range(n_side):
                x = (ix - 0.5 * (n_side - 1)) * 0.048
                for iy in range(n_side):
                    y = (iy - 0.5 * (n_side - 1)) * 0.048
                    p = b.add_particle(pos=(x, y, 0.03), vel=(0.0, 0.0, -0.5), mass=0.025, radius=0.025)
                    (pa if ix < n_side // 2 else pb).append(p)
            b.set_coloring([pa + pb])
            model = b.finalize(device="cuda:0")
            model.soft_contact_ke = 0.0
            model.soft_contact_kd = 0.0
            model.soft_contact_kf = 0.0
            model.soft_contact_mu = 0.0

            wp.synchronize_device("cuda:0")
            mem0 = wp.get_mempool_used_mem_current("cuda:0")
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
                    contact_max_per_particle=max_per_p,
                    contact_pairs=[
                        SolverCoupledADMM.ContactPair("a", "tray"),
                        SolverCoupledADMM.ContactPair("b", "tray"),
                        SolverCoupledADMM.ContactPair("a", "b"),
                    ],
                ),
            )
            wp.synchronize_device("cuda:0")
            mem_mb = (wp.get_mempool_used_mem_current("cuda:0") - mem0) / (1024.0 * 1024.0)
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(3):
                s0.clear_forces()
                solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
                s0, s1 = s1, s0
            with wp.ScopedDevice("cuda:0"), wp.ScopedCapture() as cap:
                s0.clear_forces()
                solver.step(s0, s1, ctrl, None, 1.0 / 120.0)
                s1.clear_forces()
                solver.step(s1, s0, ctrl, None, 1.0 / 120.0)
            step_ms = _time_graph(cap.graph, "cuda:0", warmup=2, iters=10) / 2.0
            pp_cap = solver._admm_dynamic_pp_contact_groups[0].capacity
            print(f"  N={n_part:4d} {label:18s} pp_cap={pp_cap:8d} vram_mb={mem_mb:7.2f} step_ms={step_ms:.3f}")
            del cap, solver, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["all", "franka", "mjc_vbd", "contact", "gripper", "scaling"], default="all")
    ap.add_argument("--world-count", type=int, default=1)
    ap.add_argument("--payload-kind", choices=["both", "xpbd-chain", "vbd-cable"], default="both")
    ap.add_argument("--case", type=str, default=None)
    args = ap.parse_args()

    if args.suite in ("all", "contact"):
        run_admm_contact_suite()
    if args.suite in ("all", "mjc_vbd"):
        run_mujoco_vbd_suite()
    if args.suite in ("all", "gripper"):
        run_rigid_soft_gripper_suite()
    if args.suite in ("all", "scaling"):
        run_injection2_scaling_suite()
    if args.suite in ("all", "franka"):
        kinds = ("xpbd-chain", "vbd-cable") if args.payload_kind == "both" else (args.payload_kind,)
        configs = [
            ("stock_i1", 1, 0, 0.0),
            ("stock_i2", 2, 0, 0.0),
            ("stock_i3", 3, 0, 0.0),
            ("stock_i5_def", 5, 0, 0.0),
            ("draft_i2_d8_diag", 2, 8, 0.0),
            ("draft_i2_d8_sec", 2, 8, 0.5),
            ("draft_i3_d8_diag", 3, 8, 0.0),
            ("draft_i3_d8_sec", 3, 8, 0.5),
        ]
        for payload_kind in kinds:
            if args.case is None:
                print(f"\n=== TASK 1: example_mujoco_franka_vbd_cable_admm_solver ({payload_kind}, world_count={args.world_count}) ===")
            for label, iters, draft, alpha in configs:
                if args.case is not None and label != args.case:
                    continue
                r = run_franka_case(label, payload_kind, args.world_count, iters, draft, alpha)
                print(
                    f"  {label:18s} ok={str(r['test_final']):5s} lift={r['lift_z_m']:+.3f}m "
                    f"trans_z={r['transport_z_m']:+.3f}m trans_xy={r['transport_xy_m']:.3f}m "
                    f"place_xy={r['place_xy_m']:.3f}m succ5={r['success_5cm']*100:5.1f}% "
                    f"succ2={r['success_2cm']*100:5.1f}% graph_ms={r['graph_frame_ms']:.2f} wall={r['wall_s']:.1f}s"
                )


if __name__ == "__main__":
    main()
