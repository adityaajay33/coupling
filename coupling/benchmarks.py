"""Multi-solver Newton coupling benchmark scenes with quantitative physics checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM, SolverSemiImplicit, SolverVBD, SolverXPBD
from newton.solvers.experimental.coupled import ModelView, SolverCoupled, SolverCoupledADMM, SolverCoupledProxy


@dataclass
class CoupledScene:
    name: str
    model: newton.Model
    solver: SolverCoupled
    state_0: newton.State
    state_1: newton.State
    control: newton.Control
    collision_pipeline: newton.CollisionPipeline
    contacts: newton.Contacts
    dt: float
    collide_outer: bool
    vram_mb: float
    meta: dict[str, Any] = field(default_factory=dict)


def _mem_mb(device) -> float:
    if not device.is_cuda:
        return 0.0
    return wp.get_mempool_used_mem_current(device) / (1024.0 * 1024.0)


def _snapshot_positions(scene: CoupledScene) -> tuple[np.ndarray, np.ndarray]:
    pq = scene.state_0.particle_q.numpy() if scene.state_0.particle_q is not None else np.empty((0, 3))
    bq = scene.state_0.body_q.numpy()[:, :3] if scene.state_0.body_q is not None else np.empty((0, 3))
    return pq, bq


def build_admm_contacts(
    *,
    grid_n: int = 8,
    admm_iterations: int = 12,
    xpbd_iterations: int = 6,
    rho: float = 45.0,
    gamma: float = 0.001,
    baumgarte: float = 0.1,
    solver_cls=SolverCoupledADMM,
    solver_kwargs: dict | None = None,
) -> CoupledScene:
    """Two XPBD particle pads dropping onto a ball-jointed SemiImplicit rigid tray."""
    particle_radius = 0.025
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))

    tray_body = builder.add_link(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()),
        mass=2.5,
        inertia=wp.mat33(np.eye(3) * 0.15),
    )
    tray_joint = builder.add_joint_ball(
        parent=-1,
        child=tray_body,
        parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()),
        child_xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()),
    )
    builder.add_articulation([tray_joint])

    tray_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    extent = max(0.34, 0.5 * grid_n * 0.055 + 0.08)
    builder.add_shape_box(tray_body, xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.025), q=wp.quat_identity()), hx=extent, hy=extent, hz=0.025, cfg=tray_cfg)
    for pos, h in [
        ((extent, 0.0, 0.075), (0.025, extent, 0.075)),
        ((-extent, 0.0, 0.075), (0.025, extent, 0.075)),
        ((0.0, extent, 0.075), (extent, 0.025, 0.075)),
        ((0.0, -extent, 0.075), (extent, 0.025, 0.075)),
    ]:
        builder.add_shape_box(tray_body, xform=wp.transform(p=wp.vec3(*pos), q=wp.quat_identity()), hx=h[0], hy=h[1], hz=h[2], cfg=tray_cfg)

    particles_a, particles_b = [], []
    spacing = 0.055
    for ix in range(grid_n):
        x = (ix - 0.5 * (grid_n - 1)) * spacing
        for iy in range(grid_n):
            y = (iy - 0.5 * (grid_n - 1)) * spacing
            is_a = ix < grid_n // 2
            vx = 0.25 if is_a else -0.25
            pid = builder.add_particle(pos=(x, y, 0.12), vel=(vx, 0.0, 0.0), mass=0.025, radius=particle_radius)
            (particles_a if is_a else particles_b).append(pid)

    all_particles = particles_a + particles_b
    builder.set_coloring([all_particles])
    model = builder.finalize()
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0
    model.soft_contact_kf = 0.0
    model.soft_contact_mu = 0.0

    mem0 = _mem_mb(model.device)
    solver = solver_cls(
        model=model,
        entries=[
            SolverCoupled.Entry("drop_a", lambda v: SolverXPBD(model=v, iterations=xpbd_iterations), particles=particles_a),
            SolverCoupled.Entry("drop_b", lambda v: SolverXPBD(model=v, iterations=xpbd_iterations), particles=particles_b),
            SolverCoupled.Entry(
                "tray",
                lambda v: SolverSemiImplicit(model=v, enable_tri_contact=False, joint_attach_ke=2.5e4, joint_attach_kd=4.0e2),
                bodies=[tray_body],
                joints=[tray_joint],
            ),
        ],
        coupling=SolverCoupledADMM.Config(
            iterations=admm_iterations,
            rho=rho,
            gamma=gamma,
            baumgarte=baumgarte,
            contact_pairs=[
                SolverCoupledADMM.ContactPair("drop_a", "tray"),
                SolverCoupledADMM.ContactPair("drop_b", "tray"),
                SolverCoupledADMM.ContactPair("drop_a", "drop_b"),
            ],
        ),
        **(solver_kwargs or {}),
    )
    vram_mb = max(0.0, _mem_mb(model.device) - mem0)

    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_1)
    pipe = newton.CollisionPipeline(model)
    return CoupledScene(
        name=f"admm_contacts_n{grid_n}",
        model=model,
        solver=solver,
        state_0=state_0,
        state_1=state_1,
        control=model.control(),
        collision_pipeline=pipe,
        contacts=pipe.contacts(),
        dt=1.0 / 120.0,
        collide_outer=False,
        vram_mb=vram_mb,
        meta={"kind": "admm_contacts", "tray_body": tray_body, "particle_radius": particle_radius, "tray_origin": np.zeros(3)},
    )


def build_admm_cloth_attach(
    *,
    cloth_dim: int = 14,
    admm_iterations: int = 6,
    vbd_iterations: int = 8,
    rho: float = 50.0,
    gamma: float = 0.1,
    baumgarte: float = 0.05,
    solver_cls=SolverCoupledADMM,
    solver_kwargs: dict | None = None,
) -> CoupledScene:
    """VBD cloth sheet coupled to a hanging SemiImplicit rigid ball + rigid pendulum payload."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()

    cloth_z = 2.0
    p_start = builder.particle_count
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5, -0.5, cloth_z),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        fix_left=True,
        fix_right=True,
        dim_x=cloth_dim,
        dim_y=cloth_dim,
        cell_x=1.0 / cloth_dim,
        cell_y=1.0 / cloth_dim,
        mass=0.05,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=10.0,
        edge_ke=0.01,
        edge_kd=1.0e-4,
        particle_radius=0.01,
    )
    mid = cloth_dim // 2
    center_p = p_start + mid * (cloth_dim + 1) + mid

    ball_r = 0.08
    ball_body = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, cloth_z - ball_r), q=wp.quat_identity()),
        mass=0.5,
        inertia=wp.mat33(np.eye(3) * 5.0e-3),
    )
    ball_joint = builder.joint_count - 1
    builder.add_shape_sphere(ball_body, radius=ball_r)
    builder.add_attachment_particle_body(center_p, ball_body, body_point=wp.vec3(0.0, 0.0, ball_r), stiffness=2.0e3)

    builder.color()
    model = builder.finalize()
    model.soft_contact_ke = 0.0
    model.soft_contact_kd = 0.0

    mem0 = _mem_mb(model.device)
    solver = solver_cls(
        model=model,
        entries=[
            SolverCoupled.Entry("rigid", lambda v: SolverSemiImplicit(model=v), bodies=[ball_body], joints=[ball_joint]),
            SolverCoupled.Entry("vbd", lambda v: SolverVBD(model=v, iterations=vbd_iterations), particles=list(range(model.particle_count))),
        ],
        coupling=SolverCoupledADMM.Config(
            iterations=admm_iterations,
            rho=rho,
            gamma=gamma,
            baumgarte=baumgarte,
        ),
        **(solver_kwargs or {}),
    )
    vram_mb = max(0.0, _mem_mb(model.device) - mem0)

    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    pipe = newton.CollisionPipeline(model)
    return CoupledScene(
        name=f"admm_cloth_attach_d{cloth_dim}",
        model=model,
        solver=solver,
        state_0=state_0,
        state_1=state_1,
        control=model.control(),
        collision_pipeline=pipe,
        contacts=pipe.contacts(),
        dt=1.0 / 240.0,
        collide_outer=False,
        vram_mb=vram_mb,
        meta={"kind": "admm_cloth_attach", "ball_body": ball_body, "center_p": center_p, "ball_r": ball_r},
    )


def _strip_xpbd_topology(view: ModelView) -> None:
    view.spring_count = 0
    view.tri_count = 0
    view.edge_count = 0
    view.tet_count = 0


def build_proxy_cloth_bed(
    *,
    cloth_dim: int = 16,
    bed_xy: int = 6,
    bed_z: int = 3,
    proxy_iterations: int = 3,
    vbd_iterations: int = 8,
    xpbd_iterations: int = 16,
    mode: str = "lagged",
    relaxation: float = 1.0,
    relaxation_mode: str = "fixed",
    mass_scale: float = 1.0,
    solver_cls=SolverCoupledProxy,
    solver_kwargs: dict | None = None,
) -> CoupledScene:
    """XPBD particle bed dropping onto a pinned VBD cloth via proxy particles."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()

    p0 = builder.particle_count
    cell = 0.70 / cloth_dim
    builder.add_cloth_grid(
        pos=wp.vec3(-0.35, -0.35, 0.38),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        fix_left=True,
        fix_right=True,
        dim_x=cloth_dim,
        dim_y=cloth_dim,
        cell_x=cell,
        cell_y=cell,
        mass=0.02,
        add_springs=True,
        spring_ke=150.0,
        spring_kd=0.75,
        tri_ke=150.0,
        tri_ka=150.0,
        tri_kd=0.0375,
        edge_ke=0.01,
        edge_kd=2.5e-6,
        particle_radius=0.025,
    )
    vbd_particles = list(range(p0, builder.particle_count))

    p1 = builder.particle_count
    builder.add_particle_grid(
        pos=wp.vec3(-0.15, -0.15, 0.48),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, -0.5),
        dim_x=bed_xy,
        dim_y=bed_xy,
        dim_z=bed_z,
        cell_x=0.05,
        cell_y=0.05,
        cell_z=0.05,
        mass=0.02,
        jitter=0.002,
        radius_mean=0.025,
    )
    xpbd_particles = list(range(p1, builder.particle_count))

    builder.color()
    model = builder.finalize()
    model.particle_mu = 0.6
    model.soft_contact_ke = 5.0e4
    model.soft_contact_kd = 500.0
    model.soft_contact_mu = 0.6

    mem0 = _mem_mb(model.device)
    solver = solver_cls(
        model=model,
        entries=[
            SolverCoupledProxy.Entry(
                "vbd",
                lambda v: SolverVBD(model=v, iterations=vbd_iterations, particle_enable_tile_solve=True, particle_enable_self_contact=False),
                particles=vbd_particles,
            ),
            SolverCoupledProxy.Entry(
                "xpbd",
                lambda v: SolverXPBD(model=v, iterations=xpbd_iterations, soft_contact_relaxation=0.85),
                particles=xpbd_particles,
                configure_view=_strip_xpbd_topology,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="vbd",
                    destination="xpbd",
                    particles=vbd_particles,
                    mass_scale=mass_scale,
                    mode=mode,
                    proxy_relaxation=relaxation,
                    proxy_relaxation_mode=relaxation_mode,
                )
            ],
            iterations=proxy_iterations,
        ),
        **(solver_kwargs or {}),
    )
    vram_mb = max(0.0, _mem_mb(model.device) - mem0)

    pipe = newton.CollisionPipeline(model)
    return CoupledScene(
        name=f"proxy_cloth_bed_d{cloth_dim}",
        model=model,
        solver=solver,
        state_0=model.state(),
        state_1=model.state(),
        control=model.control(),
        collision_pipeline=pipe,
        contacts=pipe.contacts(),
        dt=1.0 / 480.0,
        collide_outer=True,
        vram_mb=vram_mb,
        meta={"kind": "proxy_cloth_bed"},
    )


def build_proxy_vbd_mpm(
    *,
    proxy_iterations: int = 3,
    voxel_size: float = 0.10,
    vbd_iterations: int = 10,
    mpm_iterations: int = 30,
    relaxation: float = 1.0,
    relaxation_mode: str = "fixed",
    solver_cls=SolverCoupledProxy,
    solver_kwargs: dict | None = None,
) -> CoupledScene:
    """VBD tetrahedral soft cube dropping into an ImplicitMPM granular heap."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.8
    builder.add_ground_plane()
    SolverImplicitMPM.register_custom_attributes(builder)

    p0 = builder.particle_count
    builder.add_soft_grid(
        pos=wp.vec3(-0.22, -0.22, 0.90),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, -0.5),
        dim_x=4,
        dim_y=4,
        dim_z=4,
        cell_x=0.11,
        cell_y=0.11,
        cell_z=0.11,
        density=420.0,
        k_mu=2.0e4,
        k_lambda=2.0e4,
        k_damp=40.0,
        tri_ke=0.0,
        tri_ka=0.0,
        tri_kd=0.0,
        edge_ke=1.0e-2,
        edge_kd=1.0e-5,
        particle_radius=0.035,
    )
    soft_particles = list(range(p0, builder.particle_count))

    p1 = builder.particle_count
    spacing = voxel_size / 1.75
    rng = np.random.default_rng(42)
    positions, radii = [], []
    xs = np.arange(-0.85, 0.85 + 0.5 * spacing, spacing)
    ys = np.arange(-0.85, 0.85 + 0.5 * spacing, spacing)
    zs = np.arange(0.5 * spacing, 0.72 + 0.5 * spacing, spacing)
    for x in xs:
        for y in ys:
            t = max(0.0, 1.0 - (float(np.hypot(x, y)) / 0.75) ** 2)
            surf_z = 0.18 + 0.52 * t * t
            for z in zs:
                if z > surf_z:
                    break
                jit = (rng.random(3) - 0.5) * 0.45 * spacing
                positions.append([float(x + jit[0]), float(y + jit[1]), float(z + jit[2])])
                radii.append(float(0.35 * voxel_size))
    mass = float(spacing**3 * 1800.0)
    builder.add_particles(
        pos=positions,
        vel=[[0.0, 0.0, 0.0]] * len(positions),
        mass=[mass] * len(positions),
        radius=radii,
        custom_attributes={"mpm:friction": [0.5] * len(positions)},
    )
    mpm_particles = list(range(p1, builder.particle_count))

    builder.color()
    model = builder.finalize()
    model.soft_contact_ke = 5.0e4
    model.soft_contact_kd = 50.0
    model.soft_contact_mu = 0.8

    soft_local = {pid: i for i, pid in enumerate(soft_particles)}
    tri_idx = [soft_local[int(v)] for tri in model.tri_indices.numpy().reshape(-1, 3) if all(int(v) in soft_local for v in tri) for v in tri]
    soft_mesh = wp.Mesh(
        points=wp.array(model.particle_q.numpy()[soft_particles], dtype=wp.vec3, device=model.device),
        indices=wp.array(tri_idx, dtype=wp.int32, device=model.device),
        velocities=wp.zeros(len(soft_particles), dtype=wp.vec3, device=model.device),
    )

    mpm_cfg = SolverImplicitMPM.Config()
    mpm_cfg.voxel_size = voxel_size
    mpm_cfg.grid_type = "fixed"
    mpm_cfg.grid_padding = 32
    mpm_cfg.max_active_cell_count = 1 << 14
    mpm_cfg.max_iterations = mpm_iterations
    mpm_cfg.critical_fraction = 0.0
    mpm_cfg.strain_basis = "P0"
    mpm_cfg.collider_velocity_mode = "forward"

    mem0 = _mem_mb(model.device)
    solver = solver_cls(
        model=model,
        entries=[
            SolverCoupledProxy.Entry(
                "vbd",
                lambda v: SolverVBD(model=v, iterations=vbd_iterations, particle_enable_tile_solve=True, particle_enable_self_contact=False),
                particles=soft_particles,
            ),
            SolverCoupledProxy.Entry(
                "mpm",
                lambda v: SolverImplicitMPM(model=v, config=mpm_cfg),
                particles=mpm_particles,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            iterations=proxy_iterations,
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="vbd",
                    destination="mpm",
                    particles=soft_particles,
                    proxy_particles=soft_particles,
                    mass_scale=0.5,
                    mode="lagged",
                    proxy_relaxation=relaxation,
                    proxy_relaxation_mode=relaxation_mode,
                )
            ],
        ),
        **(solver_kwargs or {}),
    )
    solver.solver("mpm").setup_collider(
        collider_meshes=[soft_mesh, None],
        collider_body_ids=[None, -1],
        collider_margins=[0.02, None],
        collider_friction=[0.6, 0.8],
        collider_particle_ids=[soft_particles, None],
        model=solver.view("mpm"),
    )
    vram_mb = max(0.0, _mem_mb(model.device) - mem0)

    pipe = newton.CollisionPipeline(model)
    return CoupledScene(
        name="proxy_vbd_mpm",
        model=model,
        solver=solver,
        state_0=model.state(),
        state_1=model.state(),
        control=model.control(),
        collision_pipeline=pipe,
        contacts=pipe.contacts(),
        dt=1.0 / 240.0,
        collide_outer=True,
        vram_mb=vram_mb,
        meta={"kind": "proxy_vbd_mpm", "soft_mesh": soft_mesh, "soft_particles": soft_particles},
    )


def run_scene(scene: CoupledScene, *, steps: int, ref_positions: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Step a scene and compute physical fidelity metrics."""
    for _ in range(steps):
        scene.state_0.clear_forces()
        if scene.collide_outer:
            scene.collision_pipeline.collide(scene.state_0, scene.contacts)
        scene.solver.step(scene.state_0, scene.state_1, scene.control, scene.contacts, scene.dt)
        scene.state_0, scene.state_1 = scene.state_1, scene.state_0
    wp.synchronize()

    pq, bq = _snapshot_positions(scene)
    finite = bool(np.all(np.isfinite(pq)) and np.all(np.isfinite(bq)))
    metrics: dict[str, Any] = {"finite": finite, "positions": (pq, bq)}
    if pq.size:
        metrics["min_z"] = float(np.min(pq[:, 2]))

    kind = scene.meta["kind"]
    if kind == "admm_contacts":
        tray_pos = bq[scene.meta["tray_body"]]
        gaps = pq[:, 2] - tray_pos[2] - scene.meta["particle_radius"]
        metrics["max_penetration"] = float(max(0.0, -np.min(gaps)))
        metrics["tray_drift"] = float(np.linalg.norm(tray_pos - scene.meta["tray_origin"]))
        metrics["invariant_err"] = metrics["max_penetration"]
    elif kind == "admm_cloth_attach":
        attach_p = bq[scene.meta["ball_body"]] + np.array([0.0, 0.0, scene.meta["ball_r"]])
        metrics["attach_err"] = float(np.linalg.norm(attach_p - pq[scene.meta["center_p"]]))
        metrics["invariant_err"] = metrics["attach_err"]
    else:
        metrics["invariant_err"] = float(max(0.0, -metrics.get("min_z", 0.0)))

    if ref_positions is not None:
        ref_pq, ref_bq = ref_positions
        diffs = []
        if pq.size:
            diffs.append((pq - ref_pq).reshape(-1))
        if bq.size:
            diffs.append((bq - ref_bq).reshape(-1))
        all_d = np.concatenate(diffs) if diffs else np.zeros(1)
        metrics["pos_rmse"] = float(np.sqrt(np.mean(all_d * all_d)))
    else:
        metrics["pos_rmse"] = 0.0
    return metrics
