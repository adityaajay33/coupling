"""Drop-in subclass of Newton's SolverCoupledADMM with O(1) hash warm-starting and stateless drafting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import warp as wp
from newton._src.geometry.hashtable import (
    _HASHTABLE_EMPTY_KEY_VALUE,
    _next_power_of_two,
)
from newton._src.solvers.coupled.admm_contact_stream import (
    AdmmContactStream,
    AdmmContactType,
    admm_contact_stream_reset_count_kernel,
)
from newton._src.solvers.coupled.admm_utils import (
    _INACTIVE_U_MIN,
    body_gravity_compensation_lumped_kernel,
    particle_contact_count_reset_kernel,
    particle_gravity_compensation_lumped_kernel,
    particle_particle_contacts_hashgrid_kernel,
)
from newton._src.solvers.coupled.interface import CouplingEndpointKind
from newton._src.solvers.coupled.solver_coupled import (
    _copy_mapped_spatial_vector,
    _copy_mapped_vec3,
)
from newton._src.solvers.coupled.solver_coupled_admm import (
    SolverCoupledADMM,
    _AdmmParticleParticleContactGroup,
    _AdmmRigidParticleContactGroup,
)

from .kernels import (
    contact_dual_cache_clear_kernel,
    contact_dual_cache_snapshot_and_clear_kernel,
    contact_pp_fill_hashed_kernel,
    contact_rp_fill_hashed_kernel,
    draft_predict_body_qd_kernel,
    draft_predict_particle_qd_kernel,
)

if TYPE_CHECKING:
    from newton._src.sim import Contacts, Control, State
    from newton._src.solvers.coupled.solver_coupled import SolverEntry


@dataclass
class _DualHashCache:
    """Open-addressed GPU hash table storing previous-step active contact duals."""

    keys: wp.array
    W: wp.array
    lambda_: wp.array
    mask: int

    @classmethod
    def allocate(cls, capacity: int, device) -> _DualHashCache:
        size = max(64, _next_power_of_two(max(1, 2 * capacity)))
        keys = wp.empty(size, dtype=wp.uint64, device=device)
        keys.fill_(_HASHTABLE_EMPTY_KEY_VALUE)
        return cls(
            keys=keys,
            W=wp.zeros(size, dtype=float, device=device),
            lambda_=wp.zeros(size, dtype=wp.vec3, device=device),
            mask=size - 1,
        )


@dataclass
class _DraftScratch:
    """Per-entry stateless scratch buffers anchored on pass k for inner draft iterations."""

    uses_joint_space_body_velocities: bool = False
    body_f_base: wp.array | None = None
    body_qd_base: wp.array | None = None
    body_qd_k_base: wp.array | None = None
    particle_f_base: wp.array | None = None
    particle_qd_base: wp.array | None = None
    particle_qd_k_base: wp.array | None = None


class FastSolverCoupledADMM(SolverCoupledADMM):
    """Drop-in drop-replacement for :class:`SolverCoupledADMM` on unmodified Newton.

    Adds two orthogonal, stateless optimizations:
    1. O(1) GPU hash-indexed dual warm-starting, lazy proximal candidate allocation,
       and optional ``contact_max_per_particle`` bounding for dynamic RP/PP contacts.
    2. Stateless linearized interface drafting (``subspace_draft_iterations``) run
       between exact sub-solver passes using live articulated effective inertia.
    """

    @dataclass(frozen=True)
    class Config(SolverCoupledADMM.Config):
        subspace_draft_iterations: int = field(default=0, kw_only=True)
        """Linearized interface draft iterations run between exact ADMM passes (``0`` disables)."""

        contact_max_per_particle: int | None = field(default=None, kw_only=True)
        """Optional cap on dynamic RP/PP contact slots per particle (``None`` keeps full Cartesian)."""

    @classmethod
    def _validate_config(cls, coupling: FastSolverCoupledADMM.Config) -> None:
        super()._validate_config(coupling)
        draft_iters = getattr(coupling, "subspace_draft_iterations", 0)
        try:
            converted = int(draft_iters)
        except (TypeError, ValueError, OverflowError) as err:
            raise ValueError(
                f"ADMM subspace_draft_iterations must be an integer >= 0, got {draft_iters!r}"
            ) from err
        if isinstance(draft_iters, bool) or converted != draft_iters or converted < 0:
            raise ValueError(
                f"ADMM subspace_draft_iterations must be an integer >= 0, got {draft_iters!r}"
            )
        max_per_p = getattr(coupling, "contact_max_per_particle", None)
        if max_per_p is not None:
            cls._positive_integer(max_per_p, "ADMM contact_max_per_particle")

    def _draft_enabled(self) -> bool:
        return (
            int(getattr(self._coupling, "subspace_draft_iterations", 0)) > 0
            and int(self._coupling.iterations) > 1
        )

    @staticmethod
    def _uses_joint_space_body_velocities(entry: SolverEntry) -> bool:
        from newton._src.solvers.featherstone.solver_featherstone import (
            SolverFeatherstone,
        )
        from newton._src.solvers.mujoco.solver_mujoco import SolverMuJoCo
        from newton._src.solvers.steel.solver_steel import SolverSteel

        return entry.view.joint_count > 0 and isinstance(
            entry.solver, (SolverFeatherstone, SolverMuJoCo, SolverSteel)
        )

    def _setup_admm(self, coupling: FastSolverCoupledADMM.Config) -> None:
        self._dual_caches: dict[int, _DualHashCache] = {}
        self._draft_scratch: dict[str, _DraftScratch] = {}
        super()._setup_admm(coupling)

        if not self._draft_enabled():
            return
        for entry in self._entries.values():
            buf = self._admm_buffers[entry.name]
            scratch = _DraftScratch(
                uses_joint_space_body_velocities=self._uses_joint_space_body_velocities(
                    entry
                )
            )
            if (
                buf.body_f is not None
                and buf.body_qd_k is not None
                and entry.view.body_flags is not None
                and entry.view.body_mass is not None
                and entry.view.body_inv_mass is not None
                and entry.view.body_inertia is not None
                and entry.view.body_inv_inertia is not None
                and buf.body_effective_mass is not None
                and buf.body_effective_inertia_scalar is not None
            ):
                scratch.body_f_base = wp.empty_like(buf.body_f)
                scratch.body_qd_base = wp.empty_like(buf.body_qd_k)
                scratch.body_qd_k_base = wp.empty_like(buf.body_qd_k)
            if (
                buf.particle_f is not None
                and buf.particle_qd_k is not None
                and entry.view.particle_flags is not None
                and entry.view.particle_mass is not None
                and entry.view.particle_inv_mass is not None
            ):
                scratch.particle_f_base = wp.empty_like(buf.particle_f)
                scratch.particle_qd_base = wp.empty_like(buf.particle_qd_k)
                scratch.particle_qd_k_base = wp.empty_like(buf.particle_qd_k)
            self._draft_scratch[entry.name] = scratch

    def _build_collision_rigid_particle_contact_groups(
        self,
    ) -> list[_AdmmRigidParticleContactGroup]:
        device = self.model.device
        groups = []
        shape_body = (
            self.model.shape_body.numpy() if self.model.shape_body is not None else []
        )
        per_p = getattr(self._coupling, "contact_max_per_particle", None)

        for spec_idx, spec in enumerate(self._admm_rigid_particle_contact_specs):
            particle_candidates = sorted(self._entry_particle_sets[spec.particle_owner])
            owner_bodies = set(self._entry_body_sets[spec.body_owner])
            shape_filter = self._admm_rigid_particle_shape_filters.get(spec_idx)
            if shape_filter is None:
                shape_candidates = [
                    s
                    for s in range(self.model.shape_count)
                    if int(shape_body[s]) in owner_bodies
                ]
            else:
                shape_candidates = sorted(shape_filter)
            body_candidates = {
                int(shape_body[s]) for s in shape_candidates if 0 <= s < len(shape_body)
            }

            max_cap = len(particle_candidates) * len(shape_candidates)
            if max_cap == 0:
                continue
            capacity = (
                min(max_cap, len(particle_candidates) * int(per_p))
                if per_p is not None
                else max_cap
            )
            self._require_effective_mass(spec.body_owner, CouplingEndpointKind.BODY)
            self._require_effective_mass(
                spec.particle_owner, CouplingEndpointKind.PARTICLE
            )
            body_buf = self._admm_buffers[spec.body_owner]
            particle_buf = self._admm_buffers[spec.particle_owner]

            need_candidates = float(self._coupling.gamma) > 0.0 and (
                not body_buf.supports_dynamic_inertial_refresh
                or not particle_buf.supports_dynamic_inertial_refresh
            )
            if need_candidates:
                shape_bodies = np.asarray(shape_body, dtype=np.int32)[
                    np.asarray(shape_candidates, dtype=np.int64)
                ]
                local_bodies = self._body_local_ids(spec.body_owner, shape_bodies)
                body_global_ids = np.tile(shape_bodies, len(particle_candidates))
                particle_np = np.repeat(
                    np.asarray(particle_candidates, dtype=np.int32),
                    len(shape_candidates),
                )
                candidate_body_ids = wp.array(
                    np.tile(local_bodies, len(particle_candidates)),
                    dtype=int,
                    device=device,
                )
                candidate_particle_ids = wp.array(particle_np, dtype=int, device=device)
                candidate_W = self._compute_interface_weights(
                    body_global_ids,
                    body_buf.body_effective_mass,
                    particle_np,
                    particle_buf.particle_effective_mass,
                )
            else:
                candidate_body_ids = candidate_particle_ids = candidate_W = None

            group = _AdmmRigidParticleContactGroup(
                body_entry_name=spec.body_owner,
                particle_entry_name=spec.particle_owner,
                body_ids=wp.zeros(capacity, dtype=int, device=device),
                point_body=wp.zeros(capacity, dtype=wp.vec3, device=device),
                particle_ids=wp.zeros(capacity, dtype=int, device=device),
                normal=wp.zeros(capacity, dtype=wp.vec3, device=device),
                body_sign=wp.full(capacity, -1, dtype=int, device=device),
                W=wp.zeros(capacity, dtype=float, device=device),
                friction=wp.zeros(capacity, dtype=float, device=device),
                u=wp.zeros(capacity, dtype=wp.vec3, device=device),
                lambda_=wp.zeros(capacity, dtype=wp.vec3, device=device),
                Jv=wp.zeros(capacity, dtype=wp.vec3, device=device),
                u_min=wp.full(
                    capacity, float(_INACTIVE_U_MIN), dtype=float, device=device
                ),
                capacity=capacity,
                active_count=wp.zeros(1, dtype=int, device=device),
                active_count_max=wp.zeros(1, dtype=int, device=device),
                active=wp.zeros(capacity, dtype=int, device=device),
                shape_ids=wp.full(capacity, -1, dtype=int, device=device),
                particle_mask=self._make_int_mask_array(
                    self.model.particle_count, set(particle_candidates)
                ),
                body_mask=self._make_int_mask_array(
                    self.model.body_count, body_candidates
                ),
                shape_mask=self._make_int_mask_array(
                    self.model.shape_count, set(shape_candidates)
                ),
                candidate_body_ids=candidate_body_ids,
                candidate_particle_ids=candidate_particle_ids,
                candidate_W=candidate_W,
            )
            self._dual_caches[id(group)] = _DualHashCache.allocate(capacity, device)
            groups.append(group)

        return groups

    def _build_collision_particle_particle_contact_groups(
        self,
    ) -> list[_AdmmParticleParticleContactGroup]:
        device = self.model.device
        groups = []
        per_p = getattr(self._coupling, "contact_max_per_particle", None)

        for spec in self._admm_particle_particle_contact_specs:
            particles_a = self._particle_contact_candidates(
                spec.owner_a, spec.particles_a
            )
            particles_b = self._particle_contact_candidates(
                spec.owner_b, spec.particles_b
            )
            max_cap = len(particles_a) * len(particles_b)
            if max_cap == 0:
                continue
            capacity = (
                min(max_cap, max(len(particles_a), len(particles_b)) * int(per_p))
                if per_p is not None
                else max_cap
            )
            self._require_effective_mass(spec.owner_a, CouplingEndpointKind.PARTICLE)
            self._require_effective_mass(spec.owner_b, CouplingEndpointKind.PARTICLE)
            buf_a = self._admm_buffers[spec.owner_a]
            buf_b = self._admm_buffers[spec.owner_b]

            need_candidates = float(self._coupling.gamma) > 0.0 and (
                not buf_a.supports_dynamic_inertial_refresh
                or not buf_b.supports_dynamic_inertial_refresh
            )
            if need_candidates:
                pa_np = np.repeat(
                    np.asarray(particles_a, dtype=np.int32), len(particles_b)
                )
                pb_np = np.tile(
                    np.asarray(particles_b, dtype=np.int32), len(particles_a)
                )
                candidate_particle_ids_a = wp.array(pa_np, dtype=int, device=device)
                candidate_particle_ids_b = wp.array(pb_np, dtype=int, device=device)
                candidate_W = self._compute_interface_weights(
                    pa_np,
                    buf_a.particle_effective_mass,
                    pb_np,
                    buf_b.particle_effective_mass,
                )
            else:
                candidate_particle_ids_a = candidate_particle_ids_b = candidate_W = None

            contact_stream = AdmmContactStream.allocate(
                capacity=capacity,
                device=device,
                contact_type=AdmmContactType.PARTICLE_PARTICLE,
            )
            group = _AdmmParticleParticleContactGroup(
                particle_entry_name_a=spec.owner_a,
                particle_entry_name_b=spec.owner_b,
                particle_ids_a=wp.zeros(capacity, dtype=int, device=device),
                particle_ids_b=wp.zeros(capacity, dtype=int, device=device),
                normal=wp.zeros(capacity, dtype=wp.vec3, device=device),
                W=wp.zeros(capacity, dtype=float, device=device),
                friction=wp.zeros(capacity, dtype=float, device=device),
                u=wp.zeros(capacity, dtype=wp.vec3, device=device),
                lambda_=wp.zeros(capacity, dtype=wp.vec3, device=device),
                Jv=wp.zeros(capacity, dtype=wp.vec3, device=device),
                u_min=wp.full(
                    capacity, float(_INACTIVE_U_MIN), dtype=float, device=device
                ),
                capacity=capacity,
                active_count=wp.zeros(1, dtype=int, device=device),
                active_count_max=wp.zeros(1, dtype=int, device=device),
                active=wp.zeros(capacity, dtype=int, device=device),
                contact_stream=contact_stream,
                particle_mask_a=self._make_int_mask_array(
                    self.model.particle_count, set(particles_a)
                ),
                particle_mask_b=self._make_int_mask_array(
                    self.model.particle_count, set(particles_b)
                ),
                query_radius=2.0 * float(self.model.particle_max_radius),
                candidate_particle_ids_a=candidate_particle_ids_a,
                candidate_particle_ids_b=candidate_particle_ids_b,
                candidate_W=candidate_W,
            )
            self._dual_caches[id(group)] = _DualHashCache.allocate(capacity, device)
            groups.append(group)

        return groups

    def _refresh_collision_contact_groups(self, state_in: State) -> None:
        if (
            not self._admm_dynamic_rr_contact_groups
            and not self._admm_dynamic_rp_contact_groups
            and not self._admm_dynamic_pp_contact_groups
        ):
            return

        # Delegate RR contact refresh (and shared collision pipeline run) to stock SolverCoupledADMM.
        if self._admm_dynamic_rr_contact_groups:
            rp_groups, pp_groups = (
                self._admm_dynamic_rp_contact_groups,
                self._admm_dynamic_pp_contact_groups,
            )
            self._admm_dynamic_rp_contact_groups = []
            self._admm_dynamic_pp_contact_groups = []
            try:
                super()._refresh_collision_contact_groups(state_in)
            finally:
                self._admm_dynamic_rp_contact_groups = rp_groups
                self._admm_dynamic_pp_contact_groups = pp_groups
        elif self._admm_dynamic_rp_contact_groups:
            self._admm_collision_pipeline.collide(
                state_in, self._admm_internal_contacts
            )

        dev = self.model.device
        for group in self._admm_dynamic_rp_contact_groups:
            if group.count == 0:
                continue
            cache = self._dual_caches[id(group)]
            body_entry = self._entries[group.body_entry_name]
            body_buf = self._admm_buffers[group.body_entry_name]
            particle_buf = self._admm_buffers[group.particle_entry_name]
            wp.launch(
                contact_dual_cache_clear_kernel,
                dim=cache.keys.shape[0],
                inputs=[cache.keys],
                device=dev,
            )
            wp.launch(
                contact_dual_cache_snapshot_and_clear_kernel,
                dim=group.count,
                inputs=[
                    group.active_count,
                    group.particle_ids,
                    group.shape_ids,
                    group.active,
                    group.W,
                    group.lambda_,
                    group.Jv,
                    group.u_min,
                    cache.keys,
                    cache.W,
                    cache.lambda_,
                    cache.mask,
                ],
                device=dev,
            )
            wp.launch(
                particle_contact_count_reset_kernel,
                dim=1,
                inputs=[group.active_count],
                device=dev,
            )
            wp.launch(
                contact_rp_fill_hashed_kernel,
                dim=self._admm_internal_contacts.soft_contact_max,
                inputs=[
                    self._admm_internal_contacts.soft_contact_count,
                    self._admm_internal_contacts.soft_contact_particle,
                    self._admm_internal_contacts.soft_contact_shape,
                    self._admm_internal_contacts.soft_contact_body_pos,
                    self._admm_internal_contacts.soft_contact_normal,
                    self.model.shape_body,
                    group.particle_mask,
                    group.body_mask,
                    group.shape_mask,
                    body_entry.body_global_to_local,
                    body_buf.body_effective_mass,
                    particle_buf.particle_effective_mass,
                    self.model.shape_material_mu,
                    self.model.shape_material_friction_mode,
                    float(self.model.particle_mu),
                    int(group.count),
                    group.active_count,
                    group.active_count_max,
                    cache.keys,
                    cache.W,
                    cache.lambda_,
                    cache.mask,
                ],
                outputs=[
                    group.body_ids,
                    group.point_body,
                    group.particle_ids,
                    group.shape_ids,
                    group.active,
                    group.normal,
                    group.body_sign,
                    group.W,
                    group.friction,
                    group.lambda_,
                ],
                device=dev,
            )

        if self._admm_dynamic_pp_contact_groups:
            with wp.ScopedDevice(dev):
                self.model.particle_grid.build(
                    state_in.particle_q, radius=self._admm_particle_contact_query_radius
                )

        for group in self._admm_dynamic_pp_contact_groups:
            if group.count == 0:
                continue
            cache = self._dual_caches[id(group)]
            stream = group.contact_stream
            wp.launch(
                contact_dual_cache_clear_kernel,
                dim=cache.keys.shape[0],
                inputs=[cache.keys],
                device=dev,
            )
            wp.launch(
                contact_dual_cache_snapshot_and_clear_kernel,
                dim=group.count,
                inputs=[
                    group.active_count,
                    group.particle_ids_a,
                    group.particle_ids_b,
                    group.active,
                    group.W,
                    group.lambda_,
                    group.Jv,
                    group.u_min,
                    cache.keys,
                    cache.W,
                    cache.lambda_,
                    cache.mask,
                ],
                device=dev,
            )
            wp.launch(
                particle_contact_count_reset_kernel,
                dim=1,
                inputs=[group.active_count],
                device=dev,
            )
            wp.launch(
                admm_contact_stream_reset_count_kernel,
                dim=1,
                inputs=[stream.count],
                device=dev,
            )
            wp.launch(
                particle_particle_contacts_hashgrid_kernel,
                dim=self.model.particle_count,
                inputs=[
                    self.model.particle_grid.id,
                    state_in.particle_q,
                    self.model.particle_radius,
                    self.model.particle_flags,
                    self.model.particle_world,
                    group.particle_mask_a,
                    group.particle_mask_b,
                    float(group.query_radius),
                    int(stream.capacity),
                    stream.count,
                    stream.count_max,
                ],
                outputs=[
                    stream.particle_a,
                    stream.particle_b,
                    stream.normal,
                    stream.source_id,
                ],
                device=dev,
            )
            wp.launch(
                contact_pp_fill_hashed_kernel,
                dim=stream.capacity,
                inputs=[
                    stream.count,
                    stream.particle_a,
                    stream.particle_b,
                    stream.normal,
                    self._admm_buffers[
                        group.particle_entry_name_a
                    ].particle_effective_mass,
                    self._admm_buffers[
                        group.particle_entry_name_b
                    ].particle_effective_mass,
                    float(self.model.particle_mu),
                    int(group.count),
                    group.active_count,
                    group.active_count_max,
                    cache.keys,
                    cache.W,
                    cache.lambda_,
                    cache.mask,
                ],
                outputs=[
                    group.particle_ids_a,
                    group.particle_ids_b,
                    group.active,
                    group.normal,
                    group.W,
                    group.friction,
                    group.lambda_,
                ],
                device=dev,
            )

    def _step_coupled(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
    ) -> None:
        if not self._draft_enabled():
            super()._step_coupled(state_in, state_out, control, contacts, dt)
            return

        del state_out
        iters = int(self._coupling.iterations)
        draft_iters = int(self._coupling.subspace_draft_iterations)
        self._refresh_collision_contact_groups(state_in)
        if float(self._coupling.gamma) > 0.0:
            self._refresh_admm_proximal_masks()
            self._refresh_admm_proximal_view_overrides(refresh_supported_solvers=True)

        for name, entry in self._entries.items():
            buf = self._admm_buffers[name]
            if buf.body_q_n is not None:
                wp.copy(buf.body_q_n, entry.state_0.body_q)
                wp.copy(buf.body_qd_n, entry.state_0.body_qd)
                wp.copy(buf.body_qd_k, entry.state_0.body_qd)
            if buf.particle_q_n is not None:
                wp.copy(buf.particle_q_n, entry.state_0.particle_q)
                wp.copy(buf.particle_qd_n, entry.state_0.particle_qd)
                wp.copy(buf.particle_qd_k, entry.state_0.particle_qd)
            if buf.joint_q_n is not None:
                wp.copy(buf.joint_q_n, entry.state_0.joint_q)
                wp.copy(buf.joint_qd_n, entry.state_0.joint_qd)
                wp.copy(buf.joint_qd_k, entry.state_0.joint_qd)

        self._admm_begin_step(dt)
        for k in range(iters):
            for name, entry in self._entries.items():
                self._prepare_admm_iteration_state(
                    entry,
                    self._admm_buffers[name],
                    state_in,
                    dt,
                    iteration_restart=k > 0,
                )
            self._accumulate_admm_forces(
                k, dt, refresh_jv=k == 0, initialize_contact_u=k == 0
            )
            if k + 1 < iters:
                self._anchor_draft_base()

            for name, entry in self._entries.items():
                self._apply_admm_force_inputs(entry, self._admm_buffers[name], dt)
            for entry in self._entries.values():
                self._step_entry(entry, control, contacts, dt)

            for name, entry in self._entries.items():
                buf = self._admm_buffers[name]
                if buf.body_qd_k is not None:
                    wp.copy(buf.body_qd_k, entry.state_1.body_qd)
                if buf.particle_qd_k is not None:
                    wp.copy(buf.particle_qd_k, entry.state_1.particle_qd)
                if buf.joint_qd_k is not None:
                    wp.copy(buf.joint_qd_k, entry.state_1.joint_qd)

            self._update_admm_dual(k, dt)
            if k + 1 < iters:
                self._run_interface_draft(state_in, k, dt, draft_iters)

    def _anchor_draft_base(self) -> None:
        for name, scratch in self._draft_scratch.items():
            buf = self._admm_buffers[name]
            if scratch.body_f_base is not None:
                wp.copy(scratch.body_f_base, buf.body_f)
                wp.copy(scratch.body_qd_k_base, buf.body_qd_k)
            if scratch.particle_f_base is not None:
                wp.copy(scratch.particle_f_base, buf.particle_f)
                wp.copy(scratch.particle_qd_k_base, buf.particle_qd_k)

    def _reset_force_buffers(
        self, entry: SolverEntry, state_in: State, apply_proximal: bool
    ) -> None:
        dev = self.model.device
        buf = self._admm_buffers[entry.name]
        if buf.body_f is not None:
            if state_in.body_f is not None:
                wp.launch(
                    _copy_mapped_spatial_vector,
                    dim=entry.body_local_to_global.shape[0],
                    inputs=[entry.body_local_to_global, state_in.body_f, buf.body_f],
                    device=dev,
                )
            else:
                buf.body_f.zero_()
            if (
                apply_proximal
                and buf.body_proximal_mass is not None
                and entry.view.body_count > 0
            ):
                wp.launch(
                    body_gravity_compensation_lumped_kernel,
                    dim=entry.view.body_count,
                    inputs=[
                        buf.body_proximal_mass,
                        entry.view.body_inv_mass,
                        entry.body_gravity_acceleration,
                    ],
                    outputs=[buf.body_f],
                    device=dev,
                )
        if buf.particle_f is not None:
            if state_in.particle_f is not None:
                wp.launch(
                    _copy_mapped_vec3,
                    dim=entry.particle_local_to_global.shape[0],
                    inputs=[
                        entry.particle_local_to_global,
                        state_in.particle_f,
                        buf.particle_f,
                    ],
                    device=dev,
                )
            else:
                buf.particle_f.zero_()
            if (
                apply_proximal
                and buf.particle_proximal_mass is not None
                and entry.view.particle_count > 0
            ):
                wp.launch(
                    particle_gravity_compensation_lumped_kernel,
                    dim=entry.view.particle_count,
                    inputs=[
                        buf.particle_proximal_mass,
                        entry.view.particle_inv_mass,
                        entry.view.particle_flags,
                        entry.particle_gravity_acceleration,
                    ],
                    outputs=[buf.particle_f],
                    device=dev,
                )

    def _run_interface_draft(
        self, state_in: State, iteration_k: int, dt: float, draft_iters: int
    ) -> None:
        dev = self.model.device
        apply_proximal = float(self._coupling.gamma) > 0.0
        for name, scratch in self._draft_scratch.items():
            entry = self._entries[name]
            if scratch.body_qd_base is not None:
                wp.copy(scratch.body_qd_base, entry.state_1.body_qd)
            if scratch.particle_qd_base is not None:
                wp.copy(scratch.particle_qd_base, entry.state_1.particle_qd)

        for _ in range(draft_iters):
            for entry in self._entries.values():
                self._reset_force_buffers(entry, state_in, apply_proximal)
            self._accumulate_admm_forces(
                iteration_k, dt, refresh_jv=False, initialize_contact_u=False
            )
            for name, scratch in self._draft_scratch.items():
                entry = self._entries[name]
                buf = self._admm_buffers[name]
                if scratch.body_f_base is not None and entry.view.body_count > 0:
                    wp.launch(
                        draft_predict_body_qd_kernel,
                        dim=entry.view.body_count,
                        inputs=[
                            float(dt),
                            0 if scratch.uses_joint_space_body_velocities else 1,
                            entry.body_local_to_global,
                            entry.view.body_flags,
                            entry.view.body_inv_mass,
                            entry.view.body_inv_inertia,
                            buf.body_effective_mass,
                            buf.body_effective_inertia_scalar,
                            scratch.body_qd_base,
                            scratch.body_f_base,
                            buf.body_f,
                            scratch.body_qd_k_base,
                            buf.body_proximal_mass,
                            buf.body_proximal_inertia,
                            entry.view.body_mass,
                            entry.view.body_inertia,
                            entry.state_1.body_qd,
                            buf.body_qd_k,
                        ],
                        device=dev,
                    )
                if (
                    scratch.particle_f_base is not None
                    and entry.view.particle_count > 0
                ):
                    wp.launch(
                        draft_predict_particle_qd_kernel,
                        dim=entry.view.particle_count,
                        inputs=[
                            float(dt),
                            entry.view.particle_flags,
                            entry.view.particle_inv_mass,
                            scratch.particle_qd_base,
                            scratch.particle_f_base,
                            buf.particle_f,
                            scratch.particle_qd_k_base,
                            buf.particle_qd_k,
                            buf.particle_proximal_mass,
                            entry.view.particle_mass,
                            entry.state_1.particle_qd,
                            buf.particle_qd_k,
                        ],
                        device=dev,
                    )
            self._update_admm_dual(iteration_k, dt)
