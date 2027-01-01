"""Minimal drop-in subclass of Newton's SolverCoupledADMM with O(1) hash warm-starting and stateless drafting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import warp as wp
from newton._src.geometry.hashtable import _HASHTABLE_EMPTY_KEY_VALUE, _next_power_of_two
from newton._src.solvers.coupled.admm_contact_stream import (
    AdmmContactStream,
    AdmmContactType,
    admm_contact_stream_reset_count_kernel,
)
from newton._src.solvers.coupled.admm_utils import (
    _INACTIVE_U_MIN,
    contact_pp_fill_from_particle_contacts_kernel,
    contact_rp_fill_from_soft_contacts_kernel,
    particle_contact_count_reset_kernel,
    particle_particle_contacts_hashgrid_kernel,
)
from newton._src.solvers.coupled.interface import CouplingEndpointKind
from newton._src.solvers.coupled.solver_coupled_admm import (
    SolverCoupledADMM,
    _AdmmParticleParticleContactGroup,
    _AdmmRigidParticleContactGroup,
)

from .kernels import (
    contact_dual_cache_clear_kernel,
    contact_dual_cache_snapshot_and_clear_kernel,
    contact_dual_cache_warmstart_kernel,
    draft_predict_body_qd_kernel,
    draft_predict_particle_qd_kernel,
)

if TYPE_CHECKING:
    from newton._src.sim import Contacts, Control, State
    from newton._src.solvers.coupled.solver_coupled import SolverEntry


@dataclass
class _DualHashCache:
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
            keys, wp.zeros(size, dtype=float, device=device), wp.zeros(size, dtype=wp.vec3, device=device), size - 1
        )


@dataclass
class _DraftScratch:
    uses_joint_space_body_velocities: bool = False
    body_f_ext: wp.array | None = None
    body_f_base: wp.array | None = None
    body_qd_base: wp.array | None = None
    body_qd_k_base: wp.array | None = None
    particle_f_ext: wp.array | None = None
    particle_f_base: wp.array | None = None
    particle_qd_base: wp.array | None = None
    particle_qd_k_base: wp.array | None = None


def _common_contact_arrays(capacity: int, device) -> dict:
    return {
        "normal": wp.zeros(capacity, dtype=wp.vec3, device=device),
        "W": wp.zeros(capacity, dtype=float, device=device),
        "friction": wp.zeros(capacity, dtype=float, device=device),
        "u": wp.zeros(capacity, dtype=wp.vec3, device=device),
        "lambda_": wp.zeros(capacity, dtype=wp.vec3, device=device),
        "Jv": wp.zeros(capacity, dtype=wp.vec3, device=device),
        "u_min": wp.full(capacity, float(_INACTIVE_U_MIN), dtype=float, device=device),
        "capacity": capacity,
        "active_count": wp.zeros(1, dtype=int, device=device),
        "active_count_max": wp.zeros(1, dtype=int, device=device),
        "active": wp.zeros(capacity, dtype=int, device=device),
    }


class FastSolverCoupledADMM(SolverCoupledADMM):
    """Drop-in replacement for :class:`SolverCoupledADMM` on unmodified Newton."""

    @dataclass(frozen=True)
    class Config(SolverCoupledADMM.Config):
        subspace_draft_iterations: int = field(default=0, kw_only=True)
        contact_max_per_particle: int | None = field(default=None, kw_only=True)

    @classmethod
    def _validate_config(cls, coupling: FastSolverCoupledADMM.Config) -> None:
        super()._validate_config(coupling)
        draft = getattr(coupling, "subspace_draft_iterations", 0)
        try:
            converted = int(draft)
        except (TypeError, ValueError, OverflowError) as err:
            raise ValueError(f"ADMM subspace_draft_iterations must be an integer >= 0, got {draft!r}") from err
        if isinstance(draft, bool) or converted != draft or converted < 0:
            raise ValueError(f"ADMM subspace_draft_iterations must be an integer >= 0, got {draft!r}")
        if getattr(coupling, "contact_max_per_particle", None) is not None:
            cls._positive_integer(coupling.contact_max_per_particle, "ADMM contact_max_per_particle")

    def _draft_enabled(self) -> bool:
        return int(getattr(self._coupling, "subspace_draft_iterations", 0)) > 0 and int(self._coupling.iterations) > 1

    @staticmethod
    def _uses_joint_space_body_velocities(entry: SolverEntry) -> bool:
        from newton._src.solvers.featherstone.solver_featherstone import SolverFeatherstone
        from newton._src.solvers.mujoco.solver_mujoco import SolverMuJoCo
        from newton._src.solvers.steel.solver_steel import SolverSteel

        return entry.view.joint_count > 0 and isinstance(entry.solver, (SolverFeatherstone, SolverMuJoCo, SolverSteel))

    def _setup_admm(self, coupling: FastSolverCoupledADMM.Config) -> None:
        dev = self.model.device
        self._dual_caches: dict[int, _DualHashCache] = {}
        self._draft_scratch: dict[str, _DraftScratch] = {}
        # 1-element zero buffers short-circuit stock Newton's O(capacity) scan on j == 0.
        self._zero_i1 = wp.zeros(1, dtype=int, device=dev)
        self._zero_f1 = wp.zeros(1, dtype=float, device=dev)
        self._zero_v1 = wp.zeros(1, dtype=wp.vec3, device=dev)
        super()._setup_admm(coupling)

        if not self._draft_enabled():
            return
        for entry in self._entries.values():
            buf = self._admm_buffers[entry.name]
            s = _DraftScratch(uses_joint_space_body_velocities=self._uses_joint_space_body_velocities(entry))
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
                s.body_f_ext, s.body_f_base = wp.empty_like(buf.body_f), wp.empty_like(buf.body_f)
                s.body_qd_base, s.body_qd_k_base = wp.empty_like(buf.body_qd_k), wp.empty_like(buf.body_qd_k)
            if (
                buf.particle_f is not None
                and buf.particle_qd_k is not None
                and entry.view.particle_flags is not None
                and entry.view.particle_mass is not None
                and entry.view.particle_inv_mass is not None
            ):
                s.particle_f_ext, s.particle_f_base = wp.empty_like(buf.particle_f), wp.empty_like(buf.particle_f)
                s.particle_qd_base, s.particle_qd_k_base = (
                    wp.empty_like(buf.particle_qd_k),
                    wp.empty_like(buf.particle_qd_k),
                )
            self._draft_scratch[entry.name] = s

    def _build_collision_rigid_particle_contact_groups(self) -> list[_AdmmRigidParticleContactGroup]:
        dev, groups = self.model.device, []
        shape_body = self.model.shape_body.numpy() if self.model.shape_body is not None else []
        per_p = getattr(self._coupling, "contact_max_per_particle", None)
        for spec_idx, spec in enumerate(self._admm_rigid_particle_contact_specs):
            particles = sorted(self._entry_particle_sets[spec.particle_owner])
            owner_bodies = set(self._entry_body_sets[spec.body_owner])
            filt = self._admm_rigid_particle_shape_filters.get(spec_idx)
            shapes = (
                [s for s in range(self.model.shape_count) if int(shape_body[s]) in owner_bodies]
                if filt is None
                else sorted(filt)
            )
            bodies = {int(shape_body[s]) for s in shapes if 0 <= s < len(shape_body)}
            max_cap = len(particles) * len(shapes)
            if max_cap == 0:
                continue
            cap = min(max_cap, len(particles) * int(per_p)) if per_p is not None else max_cap
            self._require_effective_mass(spec.body_owner, CouplingEndpointKind.BODY)
            self._require_effective_mass(spec.particle_owner, CouplingEndpointKind.PARTICLE)
            b_buf, p_buf = self._admm_buffers[spec.body_owner], self._admm_buffers[spec.particle_owner]
            need_cand = float(self._coupling.gamma) > 0.0 and (
                not b_buf.supports_dynamic_inertial_refresh or not p_buf.supports_dynamic_inertial_refresh
            )
            if need_cand:
                sb = np.asarray(shape_body, dtype=np.int32)[np.asarray(shapes, dtype=np.int64)]
                p_np = np.repeat(np.asarray(particles, dtype=np.int32), len(shapes))
                cand_b = wp.array(
                    np.tile(self._body_local_ids(spec.body_owner, sb), len(particles)), dtype=int, device=dev
                )
                cand_p = wp.array(p_np, dtype=int, device=dev)
                cand_w = self._compute_interface_weights(
                    np.tile(sb, len(particles)), b_buf.body_effective_mass, p_np, p_buf.particle_effective_mass
                )
            else:
                cand_b = cand_p = cand_w = None

            group = _AdmmRigidParticleContactGroup(
                body_entry_name=spec.body_owner,
                particle_entry_name=spec.particle_owner,
                body_ids=wp.zeros(cap, dtype=int, device=dev),
                point_body=wp.zeros(cap, dtype=wp.vec3, device=dev),
                particle_ids=wp.zeros(cap, dtype=int, device=dev),
                body_sign=wp.full(cap, -1, dtype=int, device=dev),
                shape_ids=wp.full(cap, -1, dtype=int, device=dev),
                particle_mask=self._make_int_mask_array(self.model.particle_count, set(particles)),
                body_mask=self._make_int_mask_array(self.model.body_count, bodies),
                shape_mask=self._make_int_mask_array(self.model.shape_count, set(shapes)),
                candidate_body_ids=cand_b,
                candidate_particle_ids=cand_p,
                candidate_W=cand_w,
                **_common_contact_arrays(cap, dev),
            )
            self._dual_caches[id(group)] = _DualHashCache.allocate(cap, dev)
            groups.append(group)
        return groups

    def _build_collision_particle_particle_contact_groups(self) -> list[_AdmmParticleParticleContactGroup]:
        dev, groups = self.model.device, []
        per_p = getattr(self._coupling, "contact_max_per_particle", None)
        for spec in self._admm_particle_particle_contact_specs:
            pa = self._particle_contact_candidates(spec.owner_a, spec.particles_a)
            pb = self._particle_contact_candidates(spec.owner_b, spec.particles_b)
            max_cap = len(pa) * len(pb)
            if max_cap == 0:
                continue
            cap = min(max_cap, max(len(pa), len(pb)) * int(per_p)) if per_p is not None else max_cap
            self._require_effective_mass(spec.owner_a, CouplingEndpointKind.PARTICLE)
            self._require_effective_mass(spec.owner_b, CouplingEndpointKind.PARTICLE)
            ba, bb = self._admm_buffers[spec.owner_a], self._admm_buffers[spec.owner_b]
            need_cand = float(self._coupling.gamma) > 0.0 and (
                not ba.supports_dynamic_inertial_refresh or not bb.supports_dynamic_inertial_refresh
            )
            if need_cand:
                pa_np = np.repeat(np.asarray(pa, dtype=np.int32), len(pb))
                pb_np = np.tile(np.asarray(pb, dtype=np.int32), len(pa))
                cand_a, cand_b = wp.array(pa_np, dtype=int, device=dev), wp.array(pb_np, dtype=int, device=dev)
                cand_w = self._compute_interface_weights(
                    pa_np, ba.particle_effective_mass, pb_np, bb.particle_effective_mass
                )
            else:
                cand_a = cand_b = cand_w = None

            group = _AdmmParticleParticleContactGroup(
                particle_entry_name_a=spec.owner_a,
                particle_entry_name_b=spec.owner_b,
                particle_ids_a=wp.zeros(cap, dtype=int, device=dev),
                particle_ids_b=wp.zeros(cap, dtype=int, device=dev),
                contact_stream=AdmmContactStream.allocate(
                    capacity=cap, device=dev, contact_type=AdmmContactType.PARTICLE_PARTICLE
                ),
                particle_mask_a=self._make_int_mask_array(self.model.particle_count, set(pa)),
                particle_mask_b=self._make_int_mask_array(self.model.particle_count, set(pb)),
                query_radius=2.0 * float(self.model.particle_max_radius),
                candidate_particle_ids_a=cand_a,
                candidate_particle_ids_b=cand_b,
                candidate_W=cand_w,
                **_common_contact_arrays(cap, dev),
            )
            self._dual_caches[id(group)] = _DualHashCache.allocate(cap, dev)
            groups.append(group)
        return groups

    def _hash_snapshot_and_clear(self, group, ids_a: wp.array, ids_b: wp.array) -> _DualHashCache:
        dev, cache = self.model.device, self._dual_caches[id(group)]
        wp.launch(contact_dual_cache_clear_kernel, dim=cache.keys.shape[0], inputs=[cache.keys], device=dev)
        wp.launch(
            contact_dual_cache_snapshot_and_clear_kernel,
            dim=group.count,
            inputs=[
                group.active_count,
                ids_a,
                ids_b,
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
        wp.launch(particle_contact_count_reset_kernel, dim=1, inputs=[group.active_count], device=dev)
        return cache

    def _hash_warmstart(self, group, cache: _DualHashCache, ids_a: wp.array, ids_b: wp.array) -> None:
        wp.launch(
            contact_dual_cache_warmstart_kernel,
            dim=group.count,
            inputs=[
                group.active_count,
                ids_a,
                ids_b,
                group.W,
                cache.keys,
                cache.W,
                cache.lambda_,
                cache.mask,
                group.lambda_,
            ],
            device=self.model.device,
        )

    def _refresh_collision_contact_groups(self, state_in: State) -> None:
        if not (
            self._admm_dynamic_rr_contact_groups
            or self._admm_dynamic_rp_contact_groups
            or self._admm_dynamic_pp_contact_groups
        ):
            return
        if self._admm_dynamic_rr_contact_groups:
            rp, pp = self._admm_dynamic_rp_contact_groups, self._admm_dynamic_pp_contact_groups
            self._admm_dynamic_rp_contact_groups, self._admm_dynamic_pp_contact_groups = [], []
            try:
                super()._refresh_collision_contact_groups(state_in)
            finally:
                self._admm_dynamic_rp_contact_groups, self._admm_dynamic_pp_contact_groups = rp, pp
        elif self._admm_dynamic_rp_contact_groups:
            self._admm_collision_pipeline.collide(state_in, self._admm_internal_contacts)

        dev, c = self.model.device, self._admm_internal_contacts
        for g in self._admm_dynamic_rp_contact_groups:
            if g.count == 0:
                continue
            cache = self._hash_snapshot_and_clear(g, g.particle_ids, g.shape_ids)
            b_entry, b_buf, p_buf = (
                self._entries[g.body_entry_name],
                self._admm_buffers[g.body_entry_name],
                self._admm_buffers[g.particle_entry_name],
            )
            wp.launch(
                contact_rp_fill_from_soft_contacts_kernel,
                dim=c.soft_contact_max,
                inputs=[
                    c.soft_contact_count,
                    c.soft_contact_particle,
                    c.soft_contact_shape,
                    c.soft_contact_body_pos,
                    c.soft_contact_normal,
                    self.model.shape_body,
                    g.particle_mask,
                    g.body_mask,
                    g.shape_mask,
                    b_entry.body_global_to_local,
                    b_buf.body_effective_mass,
                    p_buf.particle_effective_mass,
                    self.model.shape_material_mu,
                    self.model.shape_material_friction_mode,
                    float(self.model.particle_mu),
                    int(g.count),
                    g.active_count,
                    g.active_count_max,
                    self._zero_i1,
                    self._zero_i1,
                    self._zero_i1,
                    self._zero_f1,
                    self._zero_v1,
                ],
                outputs=[
                    g.body_ids,
                    g.point_body,
                    g.particle_ids,
                    g.shape_ids,
                    g.active,
                    g.normal,
                    g.body_sign,
                    g.W,
                    g.friction,
                    g.lambda_,
                ],
                device=dev,
            )
            self._hash_warmstart(g, cache, g.particle_ids, g.shape_ids)

        if self._admm_dynamic_pp_contact_groups:
            with wp.ScopedDevice(dev):
                self.model.particle_grid.build(state_in.particle_q, radius=self._admm_particle_contact_query_radius)
        for g in self._admm_dynamic_pp_contact_groups:
            if g.count == 0:
                continue
            cache, stream = self._hash_snapshot_and_clear(g, g.particle_ids_a, g.particle_ids_b), g.contact_stream
            wp.launch(admm_contact_stream_reset_count_kernel, dim=1, inputs=[stream.count], device=dev)
            wp.launch(
                particle_particle_contacts_hashgrid_kernel,
                dim=self.model.particle_count,
                inputs=[
                    self.model.particle_grid.id,
                    state_in.particle_q,
                    self.model.particle_radius,
                    self.model.particle_flags,
                    self.model.particle_world,
                    g.particle_mask_a,
                    g.particle_mask_b,
                    float(g.query_radius),
                    int(stream.capacity),
                    stream.count,
                    stream.count_max,
                ],
                outputs=[stream.particle_a, stream.particle_b, stream.normal, stream.source_id],
                device=dev,
            )
            wp.launch(
                contact_pp_fill_from_particle_contacts_kernel,
                dim=stream.capacity,
                inputs=[
                    stream.count,
                    stream.particle_a,
                    stream.particle_b,
                    stream.normal,
                    self._admm_buffers[g.particle_entry_name_a].particle_effective_mass,
                    self._admm_buffers[g.particle_entry_name_b].particle_effective_mass,
                    float(self.model.particle_mu),
                    int(g.count),
                    g.active_count,
                    g.active_count_max,
                    self._zero_i1,
                    self._zero_i1,
                    self._zero_i1,
                    self._zero_f1,
                    self._zero_v1,
                ],
                outputs=[g.particle_ids_a, g.particle_ids_b, g.active, g.normal, g.W, g.friction, g.lambda_],
                device=dev,
            )
            self._hash_warmstart(g, cache, g.particle_ids_a, g.particle_ids_b)

    def _step_coupled(
        self, state_in: State, state_out: State, control: Control | None, contacts: Contacts | None, dt: float
    ) -> None:
        if not self._draft_enabled():
            super()._step_coupled(state_in, state_out, control, contacts, dt)
            return

        del state_out
        iters, draft_iters = int(self._coupling.iterations), int(self._coupling.subspace_draft_iterations)
        self._refresh_collision_contact_groups(state_in)
        if float(self._coupling.gamma) > 0.0:
            self._refresh_admm_proximal_masks()
            self._refresh_admm_proximal_view_overrides(refresh_supported_solvers=True)

        for name, entry in self._entries.items():
            buf = self._admm_buffers[name]
            for q_n, qd_n, qd_k, s_q, s_qd in (
                (buf.body_q_n, buf.body_qd_n, buf.body_qd_k, entry.state_0.body_q, entry.state_0.body_qd),
                (
                    buf.particle_q_n,
                    buf.particle_qd_n,
                    buf.particle_qd_k,
                    entry.state_0.particle_q,
                    entry.state_0.particle_qd,
                ),
                (buf.joint_q_n, buf.joint_qd_n, buf.joint_qd_k, entry.state_0.joint_q, entry.state_0.joint_qd),
            ):
                if q_n is not None:
                    wp.copy(q_n, s_q)
                    wp.copy(qd_n, s_qd)
                    wp.copy(qd_k, s_qd)

        self._admm_begin_step(dt)
        for k in range(iters):
            for name, entry in self._entries.items():
                self._prepare_admm_iteration_state(
                    entry, self._admm_buffers[name], state_in, dt, iteration_restart=k > 0
                )
            if k == 0:
                for name, s in self._draft_scratch.items():
                    buf = self._admm_buffers[name]
                    if s.body_f_ext is not None:
                        wp.copy(s.body_f_ext, buf.body_f)
                    if s.particle_f_ext is not None:
                        wp.copy(s.particle_f_ext, buf.particle_f)

            self._accumulate_admm_forces(k, dt, refresh_jv=k == 0, initialize_contact_u=k == 0)
            if k + 1 < iters:
                for name, s in self._draft_scratch.items():
                    buf = self._admm_buffers[name]
                    if s.body_f_base is not None:
                        wp.copy(s.body_f_base, buf.body_f)
                        wp.copy(s.body_qd_k_base, buf.body_qd_k)
                    if s.particle_f_base is not None:
                        wp.copy(s.particle_f_base, buf.particle_f)
                        wp.copy(s.particle_qd_k_base, buf.particle_qd_k)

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
                self._run_interface_draft(k, dt, draft_iters)

    def _run_interface_draft(self, iteration_k: int, dt: float, draft_iters: int) -> None:
        dev = self.model.device
        for name, s in self._draft_scratch.items():
            entry = self._entries[name]
            if s.body_qd_base is not None:
                wp.copy(s.body_qd_base, entry.state_1.body_qd)
            if s.particle_qd_base is not None:
                wp.copy(s.particle_qd_base, entry.state_1.particle_qd)

        for _ in range(draft_iters):
            for name, s in self._draft_scratch.items():
                buf = self._admm_buffers[name]
                if s.body_f_ext is not None:
                    wp.copy(buf.body_f, s.body_f_ext)
                if s.particle_f_ext is not None:
                    wp.copy(buf.particle_f, s.particle_f_ext)
            self._accumulate_admm_forces(iteration_k, dt, refresh_jv=False, initialize_contact_u=False)
            for name, s in self._draft_scratch.items():
                entry, buf = self._entries[name], self._admm_buffers[name]
                if s.body_f_base is not None and entry.view.body_count > 0:
                    wp.launch(
                        draft_predict_body_qd_kernel,
                        dim=entry.view.body_count,
                        inputs=[
                            float(dt),
                            0 if s.uses_joint_space_body_velocities else 1,
                            entry.body_local_to_global,
                            entry.view.body_flags,
                            entry.view.body_inv_mass,
                            entry.view.body_inv_inertia,
                            buf.body_effective_mass,
                            buf.body_effective_inertia_scalar,
                            s.body_qd_base,
                            s.body_f_base,
                            buf.body_f,
                            s.body_qd_k_base,
                            buf.body_proximal_mass,
                            buf.body_proximal_inertia,
                            entry.view.body_mass,
                            entry.view.body_inertia,
                            entry.state_1.body_qd,
                            buf.body_qd_k,
                        ],
                        device=dev,
                    )
                if s.particle_f_base is not None and entry.view.particle_count > 0:
                    wp.launch(
                        draft_predict_particle_qd_kernel,
                        dim=entry.view.particle_count,
                        inputs=[
                            float(dt),
                            entry.view.particle_flags,
                            entry.view.particle_inv_mass,
                            s.particle_qd_base,
                            s.particle_f_base,
                            buf.particle_f,
                            s.particle_qd_k_base,
                            buf.particle_qd_k,
                            buf.particle_proximal_mass,
                            entry.view.particle_mass,
                            entry.state_1.particle_qd,
                            buf.particle_qd_k,
                        ],
                        device=dev,
                    )
            self._update_admm_dual(iteration_k, dt)
