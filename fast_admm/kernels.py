"""Warp kernels for hash-indexed dual warm-starting and stateless interface drafting."""

from __future__ import annotations

import warp as wp
from newton._src.geometry import ParticleFlags
from newton._src.geometry.hashtable import HASHTABLE_EMPTY_KEY, _hashtable_hash
from newton._src.sim.enums import BodyFlags, ShapeFrictionMode
from newton._src.solvers.coupled.admm_utils import (
    _INACTIVE_U_MIN,
    _interface_weight,
    _rescale_lambda,
)
from newton._src.solvers.solver import contact_friction_mode

_BODY_FLAG_KINEMATIC = wp.constant(int(BodyFlags.KINEMATIC))
_PARTICLE_FLAG_ACTIVE = wp.constant(int(ParticleFlags.ACTIVE))
_PARTICLE_FLAG_ACTIVE_OR_KINEMATIC = wp.constant(
    int(ParticleFlags.ACTIVE | ParticleFlags.KINEMATIC)
)
_DUAL_CACHE_LOW32_MASK = wp.constant(wp.uint64(0xFFFFFFFF))
_DUAL_CACHE_MAX_PROBE = wp.constant(128)


# ----------------------------------------------------------------------
# O(1) GPU hash-indexed contact dual warm-start
# ----------------------------------------------------------------------


@wp.func
def _dual_cache_key(a: int, b: int) -> wp.uint64:
    return (wp.uint64(a) << wp.uint64(32)) | (wp.uint64(b) & _DUAL_CACHE_LOW32_MASK)


@wp.func
def _dual_cache_lookup(
    key: wp.uint64,
    cache_keys: wp.array[wp.uint64],
    cache_W: wp.array[float],
    cache_lambda: wp.array[wp.vec3],
    mask: int,
    weight: float,
) -> wp.vec3:
    h = _hashtable_hash(key, mask)
    for probe in range(wp.min(cache_keys.shape[0], _DUAL_CACHE_MAX_PROBE)):
        idx = (h + probe) & mask
        k = cache_keys[idx]
        if k == key:
            return _rescale_lambda(cache_lambda[idx], cache_W[idx], weight)
        if k == HASHTABLE_EMPTY_KEY:
            break
    return wp.vec3(0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def contact_dual_cache_clear_kernel(cache_keys: wp.array[wp.uint64]):
    """Clear open-addressed dual warm-start hash keys."""
    cache_keys[wp.tid()] = HASHTABLE_EMPTY_KEY


@wp.kernel(enable_backward=False)
def contact_dual_cache_snapshot_and_clear_kernel(
    active_count: wp.array[int],
    entity_a: wp.array[int],
    entity_b: wp.array[int],
    active: wp.array[int],
    W: wp.array[float],
    lambda_: wp.array[wp.vec3],
    Jv: wp.array[wp.vec3],
    u_min: wp.array[float],
    cache_keys: wp.array[wp.uint64],
    cache_W: wp.array[float],
    cache_lambda: wp.array[wp.vec3],
    mask: int,
):
    """Snapshot active contact duals into the hash table and clear the active prefix."""
    i = wp.tid()
    if i >= active_count[0]:
        return
    if active[i] != 0:
        key = _dual_cache_key(entity_a[i], entity_b[i])
        h = _hashtable_hash(key, mask)
        for probe in range(wp.min(cache_keys.shape[0], _DUAL_CACHE_MAX_PROBE)):
            idx = (h + probe) & mask
            prev = wp.atomic_cas(cache_keys, idx, HASHTABLE_EMPTY_KEY, key)
            if prev == HASHTABLE_EMPTY_KEY:
                cache_W[idx] = W[i]
                cache_lambda[idx] = lambda_[i]
                break
            if prev == key:
                break
    active[i] = 0
    lambda_[i] = wp.vec3(0.0, 0.0, 0.0)
    Jv[i] = wp.vec3(0.0, 0.0, 0.0)
    u_min[i] = _INACTIVE_U_MIN


@wp.kernel(enable_backward=False)
def contact_rp_fill_hashed_kernel(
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
    cache_keys: wp.array[wp.uint64],
    cache_W: wp.array[float],
    cache_lambda: wp.array[wp.vec3],
    cache_mask: int,
    body_id: wp.array[int],
    point_body_local: wp.array[wp.vec3],
    particle_id: wp.array[int],
    shape_id: wp.array[int],
    active: wp.array[int],
    normal: wp.array[wp.vec3],
    body_sign: wp.array[int],
    W: wp.array[float],
    friction: wp.array[float],
    lambda_: wp.array[wp.vec3],
):
    """Populate rigid-particle contacts with O(1) hash dual warm-starting."""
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
    lambda0 = _dual_cache_lookup(
        _dual_cache_key(p, s), cache_keys, cache_W, cache_lambda, cache_mask, weight
    )
    active[dst] = 1
    body_id[dst] = b_local
    point_body_local[dst] = soft_contact_body_pos[i]
    particle_id[dst] = p
    shape_id[dst] = s
    normal[dst] = n
    body_sign[dst] = -1
    W[dst] = weight
    friction[dst] = wp.sqrt(shape_material_mu[s] * particle_mu)
    if contact_friction_mode(shape_material_friction_mode, s, -1) == int(
        ShapeFrictionMode.NONE
    ):
        friction[dst] = 0.0
    lambda_[dst] = lambda0


@wp.kernel(enable_backward=False)
def contact_pp_fill_hashed_kernel(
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
    cache_keys: wp.array[wp.uint64],
    cache_W: wp.array[float],
    cache_lambda: wp.array[wp.vec3],
    cache_mask: int,
    particle_a: wp.array[int],
    particle_b: wp.array[int],
    active: wp.array[int],
    normal: wp.array[wp.vec3],
    W: wp.array[float],
    friction: wp.array[float],
    lambda_: wp.array[wp.vec3],
):
    """Populate particle-particle contacts with O(1) hash dual warm-starting."""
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
    lambda0 = _dual_cache_lookup(
        _dual_cache_key(pa, pb), cache_keys, cache_W, cache_lambda, cache_mask, weight
    )
    particle_a[dst] = pa
    particle_b[dst] = pb
    active[dst] = 1
    normal[dst] = particle_contact_normal[i]
    W[dst] = weight
    friction[dst] = particle_mu
    lambda_[dst] = lambda0


# ----------------------------------------------------------------------
# Stateless linearized interface draft kernels
# ----------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def draft_predict_particle_qd_kernel(
    dt: float,
    particle_flags: wp.array[wp.int32],
    particle_inv_mass: wp.array[float],
    v_base: wp.array[wp.vec3],
    f_base: wp.array[wp.vec3],
    f_curr: wp.array[wp.vec3],
    v_k_base: wp.array[wp.vec3],
    v_k_curr: wp.array[wp.vec3],
    prox_mass: wp.array[float],
    view_mass: wp.array[float],
    v_out: wp.array[wp.vec3],
    v_k_out: wp.array[wp.vec3],
):
    """Predict linearized particle velocity response using live lumped inverse mass."""
    i = wp.tid()
    is_dynamic = (
        particle_flags[i] & _PARTICLE_FLAG_ACTIVE_OR_KINEMATIC
    ) == _PARTICLE_FLAG_ACTIVE
    m_tot = view_mass[i]
    if not is_dynamic or particle_inv_mass[i] <= 0.0 or m_tot <= 0.0:
        v_out[i] = v_base[i]
        v_k_out[i] = v_base[i]
        return
    dp = dt * (f_curr[i] - f_base[i])
    if prox_mass[i] > 0.0:
        dp = dp + prox_mass[i] * (v_k_curr[i] - v_k_base[i])
    v_new = v_base[i] + (1.0 / m_tot) * dp
    v_out[i] = v_new
    v_k_out[i] = v_new


@wp.kernel(enable_backward=False)
def draft_predict_body_qd_kernel(
    dt: float,
    update_v_k: int,
    body_local_to_global: wp.array[int],
    body_flags: wp.array[wp.int32],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_eff_mass: wp.array[float],
    body_eff_inertia_scalar: wp.array[float],
    v_base: wp.array[wp.spatial_vector],
    f_base: wp.array[wp.spatial_vector],
    f_curr: wp.array[wp.spatial_vector],
    v_k_base: wp.array[wp.spatial_vector],
    prox_mass: wp.array[float],
    prox_inertia: wp.array[float],
    view_mass: wp.array[float],
    view_inertia: wp.array[wp.mat33],
    v_out: wp.array[wp.spatial_vector],
    v_k_out: wp.array[wp.spatial_vector],
):
    """Predict linearized body spatial velocity response using live articulated effective inertia."""
    i = wp.tid()
    if (body_flags[i] & _BODY_FLAG_KINEMATIC) != 0:
        v_out[i] = v_base[i]
        if update_v_k != 0:
            v_k_out[i] = v_base[i]
        return
    v_k_curr = v_out[i]
    g = body_local_to_global[i]
    m_tot = view_mass[i]
    I_tot = wp.max(wp.trace(view_inertia[i]) / 3.0, 0.0)

    dv_l = wp.vec3(0.0, 0.0, 0.0)
    if body_inv_mass[i] > 0.0 and m_tot > 0.0:
        m_eff = wp.max(m_tot, body_eff_mass[g] + prox_mass[i]) if g >= 0 else m_tot
        dp_l = dt * (wp.spatial_top(f_curr[i]) - wp.spatial_top(f_base[i]))
        if prox_mass[i] > 0.0:
            dp_l = dp_l + prox_mass[i] * (
                wp.spatial_top(v_k_curr) - wp.spatial_top(v_k_base[i])
            )
        dv_l = (1.0 / m_eff) * dp_l

    dv_a = wp.vec3(0.0, 0.0, 0.0)
    if wp.trace(body_inv_inertia[i]) > 0.0 and I_tot > 0.0:
        I_eff = (
            wp.max(I_tot, body_eff_inertia_scalar[g] + prox_inertia[i])
            if g >= 0
            else I_tot
        )
        dp_a = dt * (wp.spatial_bottom(f_curr[i]) - wp.spatial_bottom(f_base[i]))
        if prox_inertia[i] > 0.0:
            dp_a = dp_a + prox_inertia[i] * (
                wp.spatial_bottom(v_k_curr) - wp.spatial_bottom(v_k_base[i])
            )
        dv_a = (1.0 / I_eff) * dp_a

    v_new = wp.spatial_vector(
        wp.spatial_top(v_base[i]) + dv_l, wp.spatial_bottom(v_base[i]) + dv_a
    )
    v_out[i] = v_new
    if update_v_k != 0:
        v_k_out[i] = v_new
