"""GPU lock-free hash-indexed Dual KV Cache for Newton ADMM contact coupling."""

from __future__ import annotations

import numpy as np
import warp as wp
from newton._src.sim.enums import ShapeFrictionMode
from newton._src.solvers.coupled.admm_contact_stream import (
    AdmmContactStream,
    AdmmContactType,
    admm_contact_stream_reset_count_kernel,
)
from newton._src.solvers.coupled.admm_utils import (
    _INACTIVE_U_MIN,
    _interface_weight,
    _rescale_lambda,
    particle_particle_contacts_hashgrid_kernel,
    solve_coulomb_isotropic,
)
from newton._src.solvers.coupled.interface import CouplingEndpointKind
from newton._src.solvers.coupled.solver_coupled_admm import (
    SolverCoupledADMM,
    _AdmmParticleParticleContactGroup,
    _AdmmRigidParticleContactGroup,
)
from newton._src.solvers.solver import contact_friction_mode
from newton._src.math.spatial import velocity_at_point

_EMPTY_KEY = wp.constant(wp.int64(-1))
_MAX_PROBE = wp.constant(16)


def _next_pow2(n: int) -> int:
    p = 64
    while p < n:
        p <<= 1
    return p


@wp.func
def _pack_key(a: int, b: int) -> wp.int64:
    return (wp.int64(a) << wp.int64(32)) | (wp.int64(b) & wp.int64(0xFFFFFFFF))


@wp.func
def _hash_key(key: wp.int64, mask: int) -> int:
    # SplitMix64-style avalanche mixed down to table index.
    x = key ^ (key >> wp.int64(30))
    x = x * wp.int64(0xBF58476D1CE4E5B)
    x = x ^ (x >> wp.int64(27))
    return int(x & wp.int64(mask))


@wp.func
def _kv_lookup(
    key: wp.int64,
    cache_keys: wp.array[wp.int64],
    cache_W: wp.array[float],
    cache_lam: wp.array[wp.vec3],
    cursor: wp.array[wp.int32],
    table_size: int,
    mask: int,
    ttl: int,
    ttl_decay: float,
    new_weight: float,
) -> wp.vec3:
    cur = cursor[0]
    decay = float(1.0)
    for age in range(ttl):
        ring_slot = cur - 1 - age
        while ring_slot < 0:
            ring_slot = ring_slot + ttl
        base = ring_slot * table_size
        h = _hash_key(key, mask)
        for probe in range(_MAX_PROBE):
            idx = (h + probe) & mask
            k = cache_keys[base + idx]
            if k == key:
                return decay * _rescale_lambda(cache_lam[base + idx], cache_W[base + idx], new_weight)
            if k == _EMPTY_KEY:
                break
        decay = decay * ttl_decay
    return wp.vec3(0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def _kv_clear_slot_kernel(
    cache_keys: wp.array[wp.int64],
    cursor: wp.array[wp.int32],
    table_size: int,
):
    i = wp.tid()
    base = cursor[0] * table_size
    cache_keys[base + i] = _EMPTY_KEY


@wp.kernel(enable_backward=False)
def _kv_insert_active_kernel(
    active_count: wp.array[int],
    entity_a: wp.array[int],
    entity_b: wp.array[int],
    W: wp.array[float],
    lam: wp.array[wp.vec3],
    cache_keys: wp.array[wp.int64],
    cache_W: wp.array[float],
    cache_lam: wp.array[wp.vec3],
    cursor: wp.array[wp.int32],
    table_size: int,
    mask: int,
):
    i = wp.tid()
    if i >= active_count[0]:
        return
    key = _pack_key(entity_a[i], entity_b[i])
    base = cursor[0] * table_size
    h = _hash_key(key, mask)
    for probe in range(_MAX_PROBE):
        idx = (h + probe) & mask
        slot = base + idx
        prev = wp.atomic_cas(cache_keys, slot, _EMPTY_KEY, key)
        if prev == _EMPTY_KEY or prev == key:
            cache_W[slot] = W[i]
            cache_lam[slot] = lam[i]
            return


@wp.kernel(enable_backward=False)
def _kv_advance_cursor_kernel(cursor: wp.array[wp.int32], ttl: int):
    cursor[0] = (cursor[0] + 1) % ttl


@wp.kernel(enable_backward=False)
def _kv_lookup_batch_kernel(
    entity_a: wp.array[int],
    entity_b: wp.array[int],
    cache_keys: wp.array[wp.int64],
    cache_W: wp.array[float],
    cache_lam: wp.array[wp.vec3],
    cursor: wp.array[wp.int32],
    table_size: int,
    mask: int,
    ttl: int,
    ttl_decay: float,
    out_W: wp.array[float],
    out_lam: wp.array[wp.vec3],
):
    i = wp.tid()
    key = _pack_key(entity_a[i], entity_b[i])
    cur = cursor[0]
    decay = float(1.0)
    for age in range(ttl):
        ring_slot = cur - 1 - age
        while ring_slot < 0:
            ring_slot = ring_slot + ttl
        base = ring_slot * table_size
        h = _hash_key(key, mask)
        for probe in range(_MAX_PROBE):
            idx = (h + probe) & mask
            k = cache_keys[base + idx]
            if k == key:
                out_W[i] = cache_W[base + idx]
                out_lam[i] = decay * cache_lam[base + idx]
                return
            if k == _EMPTY_KEY:
                break
        decay = decay * ttl_decay


@wp.kernel(enable_backward=False)
def _contact_rp_fill_kv_kernel(
    soft_contact_count: wp.array[int],
    soft_contact_particle: wp.array[int],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    shape_body: wp.array[int],
    particle_owner_mask: wp.array[int],
    body_owner_mask: wp.array[int],
    shape_filter_mask: wp.array[int],
    body_global_to_local: wp.array[int],
    body_mass: wp.array[float],
    particle_mass: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    particle_mu: float,
    capacity: int,
    active_count: wp.array[int],
    active_count_max: wp.array[int],
    cache_keys: wp.array[wp.int64],
    cache_W: wp.array[float],
    cache_lam: wp.array[wp.vec3],
    cursor: wp.array[wp.int32],
    table_size: int,
    mask: int,
    ttl: int,
    ttl_decay: float,
    body_id: wp.array[int],
    point_body_local: wp.array[wp.vec3],
    particle_id: wp.array[int],
    shape_id: wp.array[int],
    normal: wp.array[wp.vec3],
    body_sign: wp.array[int],
    W: wp.array[float],
    friction: wp.array[float],
    lambda_: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= soft_contact_count[0]:
        return
    p = soft_contact_particle[i]
    s = soft_contact_shape[i]
    if p < 0 or s < 0 or particle_owner_mask[p] == 0 or shape_filter_mask[s] == 0:
        return
    b = shape_body[s]
    if b < 0 or body_owner_mask[b] == 0:
        return
    b_local = body_global_to_local[b]
    if b_local < 0:
        return
    n = soft_contact_normal[i]
    n_len = wp.length(n)
    if n_len <= 0.0:
        return
    n = n / n_len

    dst = wp.atomic_add(active_count, 0, 1)
    if dst >= capacity:
        wp.atomic_min(active_count, 0, capacity)
        wp.atomic_max(active_count_max, 0, capacity)
        return
    wp.atomic_max(active_count_max, 0, dst + 1)

    weight = _interface_weight(body_mass[b], particle_mass[p])
    key = _pack_key(p, s)
    lam0 = _kv_lookup(key, cache_keys, cache_W, cache_lam, cursor, table_size, mask, ttl, ttl_decay, weight)

    body_id[dst] = b_local
    point_body_local[dst] = soft_contact_body_pos[i]
    particle_id[dst] = p
    shape_id[dst] = s
    normal[dst] = n
    body_sign[dst] = -1
    W[dst] = weight
    mu = wp.sqrt(shape_material_mu[s] * particle_mu)
    if contact_friction_mode(shape_material_friction_mode, s, -1) == int(ShapeFrictionMode.NONE):
        mu = 0.0
    friction[dst] = mu
    lambda_[dst] = lam0


@wp.kernel(enable_backward=False)
def _contact_pp_fill_kv_kernel(
    particle_contact_count: wp.array[int],
    particle_contact_particle0: wp.array[int],
    particle_contact_particle1: wp.array[int],
    particle_contact_normal: wp.array[wp.vec3],
    particle_mass_a: wp.array[float],
    particle_mass_b: wp.array[float],
    particle_mu: float,
    capacity: int,
    active_count: wp.array[int],
    active_count_max: wp.array[int],
    cache_keys: wp.array[wp.int64],
    cache_W: wp.array[float],
    cache_lam: wp.array[wp.vec3],
    cursor: wp.array[wp.int32],
    table_size: int,
    mask: int,
    ttl: int,
    ttl_decay: float,
    particle_a: wp.array[int],
    particle_b: wp.array[int],
    normal: wp.array[wp.vec3],
    W: wp.array[float],
    friction: wp.array[float],
    lambda_: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= particle_contact_count[0]:
        return
    pa = particle_contact_particle0[i]
    pb = particle_contact_particle1[i]
    dst = wp.atomic_add(active_count, 0, 1)
    if dst >= capacity:
        wp.atomic_min(active_count, 0, capacity)
        wp.atomic_max(active_count_max, 0, capacity)
        return
    wp.atomic_max(active_count_max, 0, dst + 1)

    weight = _interface_weight(particle_mass_a[pa], particle_mass_b[pb])
    key = _pack_key(pa, pb)
    lam0 = _kv_lookup(key, cache_keys, cache_W, cache_lam, cursor, table_size, mask, ttl, ttl_decay, weight)

    particle_a[dst] = pa
    particle_b[dst] = pb
    normal[dst] = particle_contact_normal[i]
    W[dst] = weight
    friction[dst] = particle_mu
    lambda_[dst] = lam0


@wp.func
def _coulomb_u_project(jv: wp.vec3, lam: wp.vec3, W_i: float, rho: float, mu: float, n: wp.vec3, u_min_i: float) -> wp.vec3:
    p = jv
    denom = rho * W_i
    if denom > 0.0:
        p = p - lam / denom
    if u_min_i <= _INACTIVE_U_MIN:
        return p
    shifted = p - u_min_i * n
    if wp.dot(shifted, n) >= 0.0:
        return p
    return solve_coulomb_isotropic(wp.max(0.0, mu), n, shifted) + u_min_i * n


@wp.kernel(enable_backward=False)
def _fused_rp_dual_update_kernel(
    active_count: wp.array[int],
    body_id: wp.array[int],
    point_body_local: wp.array[wp.vec3],
    particle_id: wp.array[int],
    body_sign: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_qd: wp.array[wp.spatial_vector],
    particle_qd: wp.array[wp.vec3],
    u_min: wp.array[float],
    W: wp.array[float],
    rho: float,
    friction: wp.array[float],
    normal: wp.array[wp.vec3],
    Jv: wp.array[wp.vec3],
    u: wp.array[wp.vec3],
    lambda_: wp.array[wp.vec3],
):
    """Fused compute_Jv + contact_u_update + contact_lambda_update for rigid-particle contacts."""
    i = wp.tid()
    if i >= active_count[0]:
        return
    b = body_id[i]
    p = particle_id[i]
    xform = body_q[b]
    arm = wp.transform_point(xform, point_body_local[i]) - wp.transform_point(xform, body_com[b])
    bv = velocity_at_point(body_qd[b], arm)
    pv = particle_qd[p]
    jv = bv - pv if body_sign[i] > 0 else pv - bv
    Jv[i] = jv

    W_i = W[i]
    lam = lambda_[i]
    u_new = _coulomb_u_project(jv, lam, W_i, rho, friction[i], normal[i], u_min[i])
    u[i] = u_new
    lambda_[i] = lam + rho * W_i * (u_new - jv)


@wp.kernel(enable_backward=False)
def _fused_pp_dual_update_kernel(
    active_count: wp.array[int],
    particle_a: wp.array[int],
    particle_b: wp.array[int],
    particle_qd_a: wp.array[wp.vec3],
    particle_qd_b: wp.array[wp.vec3],
    u_min: wp.array[float],
    W: wp.array[float],
    rho: float,
    friction: wp.array[float],
    normal: wp.array[wp.vec3],
    Jv: wp.array[wp.vec3],
    u: wp.array[wp.vec3],
    lambda_: wp.array[wp.vec3],
):
    """Fused compute_Jv + contact_u_update + contact_lambda_update for particle-particle contacts."""
    i = wp.tid()
    if i >= active_count[0]:
        return
    jv = particle_qd_a[particle_a[i]] - particle_qd_b[particle_b[i]]
    Jv[i] = jv

    W_i = W[i]
    lam = lambda_[i]
    u_new = _coulomb_u_project(jv, lam, W_i, rho, friction[i], normal[i], u_min[i])
    u[i] = u_new
    lambda_[i] = lam + rho * W_i * (u_new - jv)


class DualKVCache:
    """Lock-free CUDA-graph-capturable ring hash table for ADMM contact dual warm-starting."""

    def __init__(self, capacity: int, device, *, ttl: int = 1, ttl_decay: float = 0.85) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.ttl = int(ttl)
        self.ttl_decay = float(ttl_decay)
        self.table_size = _next_pow2(max(64, 4 * self.capacity))
        self.mask = self.table_size - 1
        total = self.ttl * self.table_size
        self.keys = wp.full(total, -1, dtype=wp.int64, device=device)
        self.W = wp.zeros(total, dtype=float, device=device)
        self.lam = wp.zeros(total, dtype=wp.vec3, device=device)
        self.cursor = wp.zeros(1, dtype=wp.int32, device=device)

    def clear(self) -> None:
        self.keys.fill_(-1)
        self.cursor.zero_()

    def store_active(self, active_count: wp.array, entity_a: wp.array, entity_b: wp.array, W: wp.array, lam: wp.array) -> None:
        wp.launch(_kv_clear_slot_kernel, dim=self.table_size, inputs=[self.keys, self.cursor, self.table_size], device=self.device)
        wp.launch(
            _kv_insert_active_kernel,
            dim=self.capacity,
            inputs=[active_count, entity_a, entity_b, W, lam, self.keys, self.W, self.lam, self.cursor, self.table_size, self.mask],
            device=self.device,
        )
        wp.launch(_kv_advance_cursor_kernel, dim=1, inputs=[self.cursor, self.ttl], device=self.device)

    def lookup_batch(self, entity_a: wp.array, entity_b: wp.array, out_W: wp.array, out_lam: wp.array) -> None:
        wp.launch(
            _kv_lookup_batch_kernel,
            dim=entity_a.shape[0],
            inputs=[entity_a, entity_b, self.keys, self.W, self.lam, self.cursor, self.table_size, self.mask, self.ttl, self.ttl_decay],
            outputs=[out_W, out_lam],
            device=self.device,
        )


class DualKVCacheADMM(SolverCoupledADMM):
    """SolverCoupledADMM with bounded active capacity, O(1) GPU Hash Dual KV Cache, and optional fused dual updates."""

    def __init__(
        self,
        model,
        entries,
        coupling,
        *,
        contacts_per_particle: int = 16,
        ttl: int = 1,
        ttl_decay: float = 0.85,
        fuse_dual: bool = False,
    ) -> None:
        self._contacts_per_particle = int(contacts_per_particle)
        self._kv_ttl = int(ttl)
        self._kv_ttl_decay = float(ttl_decay)
        self._fuse_dual = bool(fuse_dual)
        self._rp_kv_caches: list[DualKVCache] = []
        self._pp_kv_caches: list[DualKVCache] = []
        super().__init__(model=model, entries=entries, coupling=coupling)

    def _build_collision_rigid_particle_contact_groups(self) -> list[_AdmmRigidParticleContactGroup]:
        device = self.model.device
        groups = []
        self._rp_kv_caches = []
        shape_body = self.model.shape_body.numpy() if self.model.shape_body is not None else []

        for spec_idx, spec in enumerate(self._admm_rigid_particle_contact_specs):
            particles = sorted(self._entry_particle_sets[spec.particle_owner])
            owner_bodies = set(self._entry_body_sets[spec.body_owner])
            sfilter = self._admm_rigid_particle_shape_filters.get(spec_idx)
            shapes = (
                [s for s in range(self.model.shape_count) if int(shape_body[s]) in owner_bodies]
                if sfilter is None
                else sorted(sfilter)
            )
            bodies = {int(shape_body[s]) for s in shapes if 0 <= s < len(shape_body)}
            capacity = min(len(particles) * len(shapes), self._contacts_per_particle * len(particles))
            if capacity == 0:
                continue
            self._require_effective_mass(spec.body_owner, CouplingEndpointKind.BODY)
            self._require_effective_mass(spec.particle_owner, CouplingEndpointKind.PARTICLE)

            body_buf = self._admm_buffers[spec.body_owner]
            part_buf = self._admm_buffers[spec.particle_owner]
            cand_b, cand_p, cand_w = None, None, None
            if not body_buf.supports_dynamic_inertial_refresh or not part_buf.supports_dynamic_inertial_refresh:
                s_bodies = np.asarray(shape_body, dtype=np.int32)[np.asarray(shapes, dtype=np.int64)]
                l_bodies = self._body_local_ids(spec.body_owner, s_bodies)
                b_glob = np.tile(s_bodies, len(particles))
                cand_b = wp.array(np.tile(l_bodies, len(particles)), dtype=int, device=device)
                cand_p = wp.array(np.repeat(np.asarray(particles, dtype=np.int32), len(shapes)), dtype=int, device=device)
                cand_w = self._compute_interface_weights(b_glob, body_buf.body_effective_mass, cand_p.numpy(), part_buf.particle_effective_mass)

            self._rp_kv_caches.append(DualKVCache(capacity, device, ttl=self._kv_ttl, ttl_decay=self._kv_ttl_decay))
            groups.append(
                _AdmmRigidParticleContactGroup(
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
                    u_min=wp.zeros(capacity, dtype=float, device=device),
                    capacity=capacity,
                    active_count=wp.zeros(1, dtype=int, device=device),
                    active_count_max=wp.zeros(1, dtype=int, device=device),
                    shape_ids=wp.full(capacity, -1, dtype=int, device=device),
                    particle_mask=self._make_int_mask_array(self.model.particle_count, set(particles)),
                    body_mask=self._make_int_mask_array(self.model.body_count, bodies),
                    shape_mask=self._make_int_mask_array(self.model.shape_count, set(shapes)),
                    candidate_body_ids=cand_b,
                    candidate_particle_ids=cand_p,
                    candidate_W=cand_w,
                )
            )
        return groups

    def _build_collision_particle_particle_contact_groups(self) -> list[_AdmmParticleParticleContactGroup]:
        device = self.model.device
        groups = []
        self._pp_kv_caches = []

        for spec in self._admm_particle_particle_contact_specs:
            pa = self._particle_contact_candidates(spec.owner_a, spec.particles_a)
            pb = self._particle_contact_candidates(spec.owner_b, spec.particles_b)
            capacity = min(len(pa) * len(pb), self._contacts_per_particle * len(pa))
            if capacity == 0:
                continue
            self._require_effective_mass(spec.owner_a, CouplingEndpointKind.PARTICLE)
            self._require_effective_mass(spec.owner_b, CouplingEndpointKind.PARTICLE)

            stream = AdmmContactStream.allocate(capacity=capacity, device=device, contact_type=AdmmContactType.PARTICLE_PARTICLE)
            self._pp_kv_caches.append(DualKVCache(capacity, device, ttl=self._kv_ttl, ttl_decay=self._kv_ttl_decay))
            groups.append(
                _AdmmParticleParticleContactGroup(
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
                    u_min=wp.zeros(capacity, dtype=float, device=device),
                    capacity=capacity,
                    active_count=wp.zeros(1, dtype=int, device=device),
                    active_count_max=wp.zeros(1, dtype=int, device=device),
                    contact_stream=stream,
                    particle_mask_a=self._make_int_mask_array(self.model.particle_count, set(pa)),
                    particle_mask_b=self._make_int_mask_array(self.model.particle_count, set(pb)),
                    query_radius=2.0 * float(self.model.particle_max_radius),
                )
            )
        return groups

    def _refresh_collision_contact_groups(self, state_in) -> None:
        if not self._admm_dynamic_rr_contact_groups and not self._admm_dynamic_rp_contact_groups and not self._admm_dynamic_pp_contact_groups:
            return
        dev = self.model.device

        if self._admm_dynamic_rr_contact_groups:
            super()._refresh_collision_contact_groups(state_in)
            return

        if self._admm_dynamic_rp_contact_groups:
            self._admm_collision_pipeline.collide(state_in, self._admm_internal_contacts)
            for group, cache in zip(self._admm_dynamic_rp_contact_groups, self._rp_kv_caches, strict=True):
                body_entry = self._entries[group.body_entry_name]
                body_buf = self._admm_buffers[group.body_entry_name]
                part_buf = self._admm_buffers[group.particle_entry_name]
                wp.launch(admm_contact_stream_reset_count_kernel, dim=1, inputs=[group.active_count], device=dev)
                wp.launch(
                    _contact_rp_fill_kv_kernel,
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
                        part_buf.particle_effective_mass,
                        self.model.shape_material_mu,
                        self.model.shape_material_friction_mode,
                        float(self.model.particle_mu),
                        int(group.count),
                        group.active_count,
                        group.active_count_max,
                        cache.keys,
                        cache.W,
                        cache.lam,
                        cache.cursor,
                        cache.table_size,
                        cache.mask,
                        cache.ttl,
                        cache.ttl_decay,
                    ],
                    outputs=[
                        group.body_ids,
                        group.point_body,
                        group.particle_ids,
                        group.shape_ids,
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
                self.model.particle_grid.build(state_in.particle_q, radius=self._admm_particle_contact_query_radius)
            for group, cache in zip(self._admm_dynamic_pp_contact_groups, self._pp_kv_caches, strict=True):
                stream = group.contact_stream
                wp.launch(admm_contact_stream_reset_count_kernel, dim=1, inputs=[group.active_count], device=dev)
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
                        group.particle_mask_a,
                        group.particle_mask_b,
                        float(group.query_radius),
                        int(stream.capacity),
                        stream.count,
                        stream.count_max,
                    ],
                    outputs=[stream.particle_a, stream.particle_b, stream.normal, stream.source_id],
                    device=dev,
                )
                wp.launch(
                    _contact_pp_fill_kv_kernel,
                    dim=stream.capacity,
                    inputs=[
                        stream.count,
                        stream.particle_a,
                        stream.particle_b,
                        stream.normal,
                        self._admm_buffers[group.particle_entry_name_a].particle_effective_mass,
                        self._admm_buffers[group.particle_entry_name_b].particle_effective_mass,
                        float(self.model.particle_mu),
                        int(group.count),
                        group.active_count,
                        group.active_count_max,
                        cache.keys,
                        cache.W,
                        cache.lam,
                        cache.cursor,
                        cache.table_size,
                        cache.mask,
                        cache.ttl,
                        cache.ttl_decay,
                    ],
                    outputs=[group.particle_ids_a, group.particle_ids_b, group.normal, group.W, group.friction, group.lambda_],
                    device=dev,
                )

    def _update_admm_dual(self, iteration_k: int, dt: float) -> None:
        if not self._fuse_dual or (
            self._admm_rr_groups
            or self._admm_rr_angular_groups
            or self._admm_rr_revolute_angular_groups
            or self._admm_rr_angular_friction_groups
            or self._admm_rp_groups
            or self._admm_dynamic_rr_contact_groups
        ):
            super()._update_admm_dual(iteration_k, dt)
            return
        dev = self.model.device
        rho = float(self._coupling.rho)
        for group in self._admm_dynamic_rp_contact_groups:
            body_entry = self._entries[group.body_entry_name]
            part_entry = self._entries[group.particle_entry_name]
            wp.launch(
                _fused_rp_dual_update_kernel,
                dim=group.count,
                inputs=[
                    group.active_count,
                    group.body_ids,
                    group.point_body,
                    group.particle_ids,
                    group.body_sign,
                    body_entry.state_0.body_q,
                    body_entry.view.body_com,
                    body_entry.state_1.body_qd,
                    part_entry.state_1.particle_qd,
                    group.u_min,
                    group.W,
                    rho,
                    group.friction,
                    group.normal,
                    group.Jv,
                    group.u,
                    group.lambda_,
                ],
                device=dev,
            )
        for group in self._admm_dynamic_pp_contact_groups:
            entry_a = self._entries[group.particle_entry_name_a]
            entry_b = self._entries[group.particle_entry_name_b]
            wp.launch(
                _fused_pp_dual_update_kernel,
                dim=group.count,
                inputs=[
                    group.active_count,
                    group.particle_ids_a,
                    group.particle_ids_b,
                    entry_a.state_1.particle_qd,
                    entry_b.state_1.particle_qd,
                    group.u_min,
                    group.W,
                    rho,
                    group.friction,
                    group.normal,
                    group.Jv,
                    group.u,
                    group.lambda_,
                ],
                device=dev,
            )

    def _step_coupled(self, state_in, state_out, control, contacts, dt: float) -> None:
        super()._step_coupled(state_in, state_out, control, contacts, dt)
        for group, cache in zip(self._admm_dynamic_rp_contact_groups, self._rp_kv_caches, strict=True):
            cache.store_active(group.active_count, group.particle_ids, group.shape_ids, group.W, group.lambda_)
        for group, cache in zip(self._admm_dynamic_pp_contact_groups, self._pp_kv_caches, strict=True):
            cache.store_active(group.active_count, group.particle_ids_a, group.particle_ids_b, group.W, group.lambda_)

    def _reset_coupling_state(self, state, *, world_mask=None, flags=None) -> None:
        super()._reset_coupling_state(state, world_mask=world_mask, flags=flags)
        if world_mask is None:
            for cache in (*self._rp_kv_caches, *self._pp_kv_caches):
                cache.clear()
