"""Speculative Subspace Response KV Cache for Newton ADMM coupling (Prefill -> Draft -> Verify)."""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp
from newton._src.solvers.coupled.admm_utils import (
    body_gravity_compensation_lumped_kernel,
    particle_gravity_compensation_lumped_kernel,
)
from newton._src.solvers.coupled.solver_coupled import _copy_mapped_spatial_vector, _copy_mapped_vec3

from coupling.dual_kv_cache import DualKVCacheADMM


@dataclass
class _SpeculativeBuffers:
    body_f_base: wp.array | None = None
    body_qd_base: wp.array | None = None
    body_qd_k_base: wp.array | None = None
    body_c_lin: wp.array | None = None
    body_c_ang: wp.array | None = None
    body_inertia_scalar: wp.array | None = None
    particle_f_base: wp.array | None = None
    particle_qd_base: wp.array | None = None
    particle_qd_k_base: wp.array | None = None
    particle_c: wp.array | None = None


@wp.kernel(enable_backward=False)
def _init_particle_compliance_kernel(
    dt: float,
    init_scale: float,
    particle_mass: wp.array[float],
    particle_inv_mass: wp.array[float],
    compliance: wp.array[float],
):
    i = wp.tid()
    if particle_inv_mass[i] > 0.0 and particle_mass[i] > 0.0:
        compliance[i] = init_scale * dt / particle_mass[i]
    else:
        compliance[i] = 0.0


@wp.kernel(enable_backward=False)
def _init_body_compliance_kernel(
    dt: float,
    init_scale: float,
    body_mass: wp.array[float],
    body_inv_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_inertia_scalar: wp.array[float],
    c_lin: wp.array[float],
    c_ang: wp.array[float],
):
    i = wp.tid()
    I_s = wp.max((body_inertia[i][0, 0] + body_inertia[i][1, 1] + body_inertia[i][2, 2]) / 3.0, 0.0)
    body_inertia_scalar[i] = I_s
    if body_inv_mass[i] > 0.0 and body_mass[i] > 0.0:
        c_lin[i] = init_scale * dt / body_mass[i]
        c_ang[i] = init_scale * dt / I_s if I_s > 0.0 else 0.0
    else:
        c_lin[i] = 0.0
        c_ang[i] = 0.0


@wp.kernel(enable_backward=False)
def _speculative_predict_particle_qd_kernel(
    v_base: wp.array[wp.vec3],
    f_base: wp.array[wp.vec3],
    f_curr: wp.array[wp.vec3],
    v_k_base: wp.array[wp.vec3],
    v_k_curr: wp.array[wp.vec3],
    prox_mass: wp.array[float],
    view_mass: wp.array[float],
    compliance: wp.array[float],
    v_out: wp.array[wp.vec3],
    v_k_out: wp.array[wp.vec3],
):
    i = wp.tid()
    df = f_curr[i] - f_base[i]
    prox_shift = wp.vec3(0.0, 0.0, 0.0)
    m_tot = view_mass[i]
    if m_tot > 0.0 and prox_mass[i] > 0.0:
        prox_shift = (prox_mass[i] / m_tot) * (v_k_curr[i] - v_k_base[i])
    v_new = v_base[i] + prox_shift + compliance[i] * df
    v_out[i] = v_new
    v_k_out[i] = v_new


@wp.kernel(enable_backward=False)
def _speculative_predict_body_qd_kernel(
    v_base: wp.array[wp.spatial_vector],
    f_base: wp.array[wp.spatial_vector],
    f_curr: wp.array[wp.spatial_vector],
    v_k_base: wp.array[wp.spatial_vector],
    v_k_curr: wp.array[wp.spatial_vector],
    prox_mass: wp.array[float],
    prox_inertia: wp.array[float],
    view_mass: wp.array[float],
    view_inertia_scalar: wp.array[float],
    c_lin: wp.array[float],
    c_ang: wp.array[float],
    v_out: wp.array[wp.spatial_vector],
    v_k_out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    df_l = wp.spatial_top(f_curr[i]) - wp.spatial_top(f_base[i])
    df_a = wp.spatial_bottom(f_curr[i]) - wp.spatial_bottom(f_base[i])

    p_l = wp.vec3(0.0, 0.0, 0.0)
    if view_mass[i] > 0.0 and prox_mass[i] > 0.0:
        p_l = (prox_mass[i] / view_mass[i]) * (wp.spatial_top(v_k_curr[i]) - wp.spatial_top(v_k_base[i]))

    p_a = wp.vec3(0.0, 0.0, 0.0)
    if view_inertia_scalar[i] > 0.0 and prox_inertia[i] > 0.0:
        p_a = (prox_inertia[i] / view_inertia_scalar[i]) * (wp.spatial_bottom(v_k_curr[i]) - wp.spatial_bottom(v_k_base[i]))

    v_l = wp.spatial_top(v_base[i]) + p_l + c_lin[i] * df_l
    v_a = wp.spatial_bottom(v_base[i]) + p_a + c_ang[i] * df_a
    v_new = wp.spatial_vector(v_l, v_a)
    v_out[i] = v_new
    v_k_out[i] = v_new


@wp.kernel(enable_backward=False)
def update_particle_secant_kv_kernel(
    dt: float,
    ema_alpha: float,
    particle_mass: wp.array[float],
    prox_mass: wp.array[float],
    f_base: wp.array[wp.vec3],
    f_ver: wp.array[wp.vec3],
    v_base: wp.array[wp.vec3],
    v_ver: wp.array[wp.vec3],
    v_k_base: wp.array[wp.vec3],
    v_k_ver: wp.array[wp.vec3],
    compliance: wp.array[float],
):
    """Learn per-particle effective compliance from exact (Key=df, Value=dv_force) pairs with curvature gate."""
    i = wp.tid()
    m = particle_mass[i]
    if m <= 0.0:
        return
    df = f_ver[i] - f_base[i]
    df2 = wp.dot(df, df)
    if df2 <= 1.0e-12:
        return
    prox_shift = (prox_mass[i] / m) * (v_k_ver[i] - v_k_base[i]) if prox_mass[i] > 0.0 else wp.vec3(0.0, 0.0, 0.0)
    dv = (v_ver[i] - v_base[i]) - prox_shift
    proj = wp.dot(df, dv)
    if proj <= 0.0:
        return
    c_max = dt / m
    c_obs = wp.clamp(proj / df2, 0.05 * c_max, c_max)
    compliance[i] = (1.0 - ema_alpha) * compliance[i] + ema_alpha * c_obs


@wp.kernel(enable_backward=False)
def update_body_secant_kv_kernel(
    dt: float,
    ema_alpha: float,
    body_mass: wp.array[float],
    body_inertia_scalar: wp.array[float],
    prox_mass: wp.array[float],
    prox_inertia: wp.array[float],
    f_base: wp.array[wp.spatial_vector],
    f_ver: wp.array[wp.spatial_vector],
    v_base: wp.array[wp.spatial_vector],
    v_ver: wp.array[wp.spatial_vector],
    v_k_base: wp.array[wp.spatial_vector],
    v_k_ver: wp.array[wp.spatial_vector],
    c_lin: wp.array[float],
    c_ang: wp.array[float],
):
    """Learn per-body linear and angular compliance from exact (Key=df, Value=dv_force) pairs."""
    i = wp.tid()
    df_l = wp.spatial_top(f_ver[i]) - wp.spatial_top(f_base[i])
    df_l2 = wp.dot(df_l, df_l)
    if body_mass[i] > 0.0 and df_l2 > 1.0e-12:
        p_l = (prox_mass[i] / body_mass[i]) * (wp.spatial_top(v_k_ver[i]) - wp.spatial_top(v_k_base[i])) if prox_mass[i] > 0.0 else wp.vec3(0.0, 0.0, 0.0)
        dv_l = (wp.spatial_top(v_ver[i]) - wp.spatial_top(v_base[i])) - p_l
        proj_l = wp.dot(df_l, dv_l)
        if proj_l >= 0.0:
            c_obs = wp.clamp(proj_l / df_l2, 0.0, dt / body_mass[i])
            c_lin[i] = (1.0 - ema_alpha) * c_lin[i] + ema_alpha * c_obs

    df_a = wp.spatial_bottom(f_ver[i]) - wp.spatial_bottom(f_base[i])
    df_a2 = wp.dot(df_a, df_a)
    if body_inertia_scalar[i] > 0.0 and df_a2 > 1.0e-12:
        p_a = (prox_inertia[i] / body_inertia_scalar[i]) * (wp.spatial_bottom(v_k_ver[i]) - wp.spatial_bottom(v_k_base[i])) if prox_inertia[i] > 0.0 else wp.vec3(0.0, 0.0, 0.0)
        dv_a = (wp.spatial_bottom(v_ver[i]) - wp.spatial_bottom(v_base[i])) - p_a
        proj_a = wp.dot(df_a, dv_a)
        if proj_a >= 0.0:
            c_obs = wp.clamp(proj_a / df_a2, 0.0, dt / body_inertia_scalar[i])
            c_ang[i] = (1.0 - ema_alpha) * c_ang[i] + ema_alpha * c_obs


class SpeculativeSubspaceADMM(DualKVCacheADMM):
    """ADMM coupler using Prefill -> Speculative KV-Compliance Draft -> Exact Verify."""

    def __init__(
        self,
        model,
        entries,
        coupling,
        *,
        draft_iters: int = 8,
        verify_rounds: int = 1,
        learn_secant: bool = True,
        secant_alpha: float = 0.5,
        init_scale: float = 1.0,
        contacts_per_particle: int = 16,
        ttl: int = 1,
        fuse_dual: bool = True,
    ) -> None:
        self._draft_iters = int(draft_iters)
        self._verify_rounds = int(verify_rounds)
        self._learn_secant = bool(learn_secant)
        self._secant_alpha = float(secant_alpha)
        self._init_scale = float(init_scale)
        self._spec_buffers: dict[str, _SpeculativeBuffers] = {}
        self._spec_initialized = False
        self._skip_refresh = False
        super().__init__(
            model=model,
            entries=entries,
            coupling=coupling,
            contacts_per_particle=contacts_per_particle,
            ttl=ttl,
            fuse_dual=fuse_dual,
        )
        self._allocate_speculative_buffers()

    def _allocate_speculative_buffers(self) -> None:
        dev = self.model.device
        for name, buf in self._admm_buffers.items():
            sb = _SpeculativeBuffers()
            if buf.body_f is not None and buf.body_qd_k is not None:
                n = buf.body_qd_k.shape[0]
                sb.body_f_base = wp.empty_like(buf.body_f)
                sb.body_qd_base = wp.empty_like(buf.body_qd_k)
                sb.body_qd_k_base = wp.empty_like(buf.body_qd_k)
                sb.body_c_lin = wp.zeros(n, dtype=float, device=dev)
                sb.body_c_ang = wp.zeros(n, dtype=float, device=dev)
                sb.body_inertia_scalar = wp.zeros(n, dtype=float, device=dev)
            if buf.particle_f is not None and buf.particle_qd_k is not None:
                n = buf.particle_qd_k.shape[0]
                sb.particle_f_base = wp.empty_like(buf.particle_f)
                sb.particle_qd_base = wp.empty_like(buf.particle_qd_k)
                sb.particle_qd_k_base = wp.empty_like(buf.particle_qd_k)
                sb.particle_c = wp.zeros(n, dtype=float, device=dev)
            self._spec_buffers[name] = sb

    def _init_compliances(self, dt: float) -> None:
        dev = self.model.device
        for name, entry in self._entries.items():
            sb = self._spec_buffers[name]
            if sb.body_c_lin is not None and entry.view.body_count > 0:
                wp.launch(
                    _init_body_compliance_kernel,
                    dim=entry.view.body_count,
                    inputs=[dt, self._init_scale, entry.view.body_mass, entry.view.body_inv_mass, entry.view.body_inertia, sb.body_inertia_scalar, sb.body_c_lin, sb.body_c_ang],
                    device=dev,
                )
            if sb.particle_c is not None and entry.view.particle_count > 0:
                wp.launch(
                    _init_particle_compliance_kernel,
                    dim=entry.view.particle_count,
                    inputs=[dt, self._init_scale, entry.view.particle_mass, entry.view.particle_inv_mass, sb.particle_c],
                    device=dev,
                )
        self._spec_initialized = True

    def _reset_draft_forces(self, state_in) -> None:
        dev = self.model.device
        apply_prox = float(self._coupling.gamma) > 0.0
        for name, entry in self._entries.items():
            buf = self._admm_buffers[name]
            if buf.body_f is not None:
                if state_in.body_f is not None:
                    wp.launch(_copy_mapped_spatial_vector, dim=entry.body_local_to_global.shape[0], inputs=[entry.body_local_to_global, state_in.body_f, buf.body_f], device=dev)
                else:
                    buf.body_f.zero_()
                if apply_prox and buf.body_proximal_mass is not None and entry.view.body_count > 0:
                    wp.launch(body_gravity_compensation_lumped_kernel, dim=entry.view.body_count, inputs=[buf.body_proximal_mass, entry.view.body_inv_mass, entry.body_gravity_acceleration], outputs=[buf.body_f], device=dev)
            if buf.particle_f is not None:
                if state_in.particle_f is not None:
                    wp.launch(_copy_mapped_vec3, dim=entry.particle_local_to_global.shape[0], inputs=[entry.particle_local_to_global, state_in.particle_f, buf.particle_f], device=dev)
                else:
                    buf.particle_f.zero_()
                if apply_prox and buf.particle_proximal_mass is not None and entry.view.particle_count > 0:
                    wp.launch(particle_gravity_compensation_lumped_kernel, dim=entry.view.particle_count, inputs=[buf.particle_proximal_mass, entry.view.particle_inv_mass, entry.view.particle_flags, entry.particle_gravity_acceleration], outputs=[buf.particle_f], device=dev)

    def _anchor_prefill_base(self) -> None:
        for name, entry in self._entries.items():
            buf = self._admm_buffers[name]
            sb = self._spec_buffers[name]
            if sb.body_f_base is not None:
                wp.copy(sb.body_f_base, buf.body_f)
                wp.copy(sb.body_qd_k_base, buf.body_qd_k)
            if sb.particle_f_base is not None:
                wp.copy(sb.particle_f_base, buf.particle_f)
                wp.copy(sb.particle_qd_k_base, buf.particle_qd_k)

    def _record_prefill_velocities(self) -> None:
        for name, entry in self._entries.items():
            buf = self._admm_buffers[name]
            sb = self._spec_buffers[name]
            if sb.body_qd_base is not None:
                wp.copy(sb.body_qd_base, entry.state_1.body_qd)
                wp.copy(buf.body_qd_k, entry.state_1.body_qd)
            if sb.particle_qd_base is not None:
                wp.copy(sb.particle_qd_base, entry.state_1.particle_qd)
                wp.copy(buf.particle_qd_k, entry.state_1.particle_qd)
            if buf.joint_qd_k is not None:
                wp.copy(buf.joint_qd_k, entry.state_1.joint_qd)

    def _step_all_entries(self, control, contacts, dt: float) -> None:
        for entry in self._entries.values():
            self._step_entry(entry, control, contacts, dt)

    def _step_coupled(self, state_in, state_out, control, contacts, dt: float) -> None:
        del state_out
        dev = self.model.device
        if not self._skip_refresh:
            self._refresh_collision_contact_groups(state_in)
        if float(self._coupling.gamma) > 0.0:
            self._refresh_admm_proximal_masks()
            self._refresh_admm_proximal_view_overrides(refresh_supported_solvers=True)

        if not self._spec_initialized:
            self._init_compliances(dt)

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

        # Phase 1: PREFILL (1 exact sub-solver step per entry)
        for name, entry in self._entries.items():
            self._prepare_admm_iteration_state(entry, self._admm_buffers[name], state_in, dt, iteration_restart=False)
        self._accumulate_admm_forces(0, dt, refresh_jv=True, initialize_contact_u=True)
        self._anchor_prefill_base()
        for name, entry in self._entries.items():
            self._apply_admm_force_inputs(entry, self._admm_buffers[name], dt)
        self._step_all_entries(control, contacts, dt)
        self._record_prefill_velocities()
        self._update_admm_dual(0, dt)

        # Phase 2 & 3: SPECULATIVE SUBSPACE DRAFT -> EXACT VERIFY
        for r in range(self._verify_rounds):
            for d in range(self._draft_iters):
                self._reset_draft_forces(state_in)
                self._accumulate_admm_forces(d + 1, dt, refresh_jv=False, initialize_contact_u=False)
                for name, entry in self._entries.items():
                    buf = self._admm_buffers[name]
                    sb = self._spec_buffers[name]
                    if sb.body_c_lin is not None and entry.view.body_count > 0:
                        wp.launch(
                            _speculative_predict_body_qd_kernel,
                            dim=entry.view.body_count,
                            inputs=[sb.body_qd_base, sb.body_f_base, buf.body_f, sb.body_qd_k_base, buf.body_qd_k, buf.body_proximal_mass, buf.body_proximal_inertia, entry.view.body_mass, sb.body_inertia_scalar, sb.body_c_lin, sb.body_c_ang, entry.state_1.body_qd, buf.body_qd_k],
                            device=dev,
                        )
                    if sb.particle_c is not None and entry.view.particle_count > 0:
                        wp.launch(
                            _speculative_predict_particle_qd_kernel,
                            dim=entry.view.particle_count,
                            inputs=[sb.particle_qd_base, sb.particle_f_base, buf.particle_f, sb.particle_qd_k_base, buf.particle_qd_k, buf.particle_proximal_mass, entry.view.particle_mass, sb.particle_c, entry.state_1.particle_qd, buf.particle_qd_k],
                            device=dev,
                        )
                self._update_admm_dual(d + 1, dt)

            # Exact VERIFY pass
            for name, entry in self._entries.items():
                self._prepare_admm_iteration_state(entry, self._admm_buffers[name], state_in, dt, iteration_restart=True)
            self._accumulate_admm_forces(self._draft_iters + 1, dt, refresh_jv=False, initialize_contact_u=False)
            for name, entry in self._entries.items():
                self._apply_admm_force_inputs(entry, self._admm_buffers[name], dt)
            self._step_all_entries(control, contacts, dt)

            # Update KV response compliance cache from exact (f_verify - f_base, dv_force)
            if self._learn_secant:
                for name, entry in self._entries.items():
                    buf = self._admm_buffers[name]
                    sb = self._spec_buffers[name]
                    if sb.body_c_lin is not None and entry.view.body_count > 0:
                        wp.launch(
                            update_body_secant_kv_kernel,
                            dim=entry.view.body_count,
                            inputs=[dt, self._secant_alpha, entry.view.body_mass, sb.body_inertia_scalar, buf.body_proximal_mass, buf.body_proximal_inertia, sb.body_f_base, buf.body_f, sb.body_qd_base, entry.state_1.body_qd, sb.body_qd_k_base, buf.body_qd_k, sb.body_c_lin, sb.body_c_ang],
                            device=dev,
                        )
                    if sb.particle_c is not None and entry.view.particle_count > 0:
                        wp.launch(
                            update_particle_secant_kv_kernel,
                            dim=entry.view.particle_count,
                            inputs=[dt, self._secant_alpha, entry.view.particle_mass, buf.particle_proximal_mass, sb.particle_f_base, buf.particle_f, sb.particle_qd_base, entry.state_1.particle_qd, sb.particle_qd_k_base, buf.particle_qd_k, sb.particle_c],
                            device=dev,
                        )

            if r + 1 < self._verify_rounds:
                self._anchor_prefill_base()
                self._record_prefill_velocities()
            else:
                for name, entry in self._entries.items():
                    buf = self._admm_buffers[name]
                    if buf.body_qd_k is not None:
                        wp.copy(buf.body_qd_k, entry.state_1.body_qd)
                    if buf.particle_qd_k is not None:
                        wp.copy(buf.particle_qd_k, entry.state_1.particle_qd)
                    if buf.joint_qd_k is not None:
                        wp.copy(buf.joint_qd_k, entry.state_1.joint_qd)
            self._update_admm_dual(self._draft_iters + 1, dt)

        for group, cache in zip(self._admm_dynamic_rp_contact_groups, self._rp_kv_caches, strict=True):
            cache.store_active(group.active_count, group.particle_ids, group.shape_ids, group.W, group.lambda_)
        for group, cache in zip(self._admm_dynamic_pp_contact_groups, self._pp_kv_caches, strict=True):
            cache.store_active(group.active_count, group.particle_ids_a, group.particle_ids_b, group.W, group.lambda_)

    def _reset_coupling_state(self, state, *, world_mask=None, flags=None) -> None:
        super()._reset_coupling_state(state, world_mask=world_mask, flags=flags)
        if world_mask is None:
            self._spec_initialized = False
