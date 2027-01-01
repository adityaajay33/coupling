"""Minimal Warp kernels for O(1) hash dual warm-starting and stateless interface drafting."""

from __future__ import annotations

import warp as wp
from newton._src.geometry import ParticleFlags
from newton._src.geometry.hashtable import HASHTABLE_EMPTY_KEY, _hashtable_hash
from newton._src.sim.enums import BodyFlags
from newton._src.solvers.coupled.admm_utils import _INACTIVE_U_MIN, _rescale_lambda

_BODY_FLAG_KINEMATIC = wp.constant(int(BodyFlags.KINEMATIC))
_PARTICLE_FLAG_ACTIVE = wp.constant(int(ParticleFlags.ACTIVE))
_PARTICLE_FLAG_ACTIVE_OR_KINEMATIC = wp.constant(int(ParticleFlags.ACTIVE | ParticleFlags.KINEMATIC))
_DUAL_CACHE_LOW32_MASK = wp.constant(wp.uint64(0xFFFFFFFF))
_DUAL_CACHE_MAX_PROBE = wp.constant(128)


@wp.func
def _dual_cache_key(a: int, b: int) -> wp.uint64:
    return (wp.uint64(a) << wp.uint64(32)) | (wp.uint64(b) & _DUAL_CACHE_LOW32_MASK)


@wp.kernel(enable_backward=False)
def contact_dual_cache_clear_kernel(cache_keys: wp.array[wp.uint64]):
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
    """Hash active contact duals from last step and clear only the active prefix."""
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
def contact_dual_cache_warmstart_kernel(
    active_count: wp.array[int],
    entity_a: wp.array[int],
    entity_b: wp.array[int],
    W: wp.array[float],
    cache_keys: wp.array[wp.uint64],
    cache_W: wp.array[float],
    cache_lambda: wp.array[wp.vec3],
    mask: int,
    lambda_: wp.array[wp.vec3],
):
    """O(1) hash lookup to warm-start active contact duals populated by stock Newton fill kernels."""
    i = wp.tid()
    if i >= active_count[0]:
        return
    key = _dual_cache_key(entity_a[i], entity_b[i])
    h = _hashtable_hash(key, mask)
    for probe in range(wp.min(cache_keys.shape[0], _DUAL_CACHE_MAX_PROBE)):
        idx = (h + probe) & mask
        k = cache_keys[idx]
        if k == key:
            lambda_[i] = _rescale_lambda(cache_lambda[idx], cache_W[idx], W[i])
            return
        if k == HASHTABLE_EMPTY_KEY:
            return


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
    """Linearized particle velocity prediction using live lumped inverse mass."""
    i = wp.tid()
    is_dynamic = (particle_flags[i] & _PARTICLE_FLAG_ACTIVE_OR_KINEMATIC) == _PARTICLE_FLAG_ACTIVE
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
    """Linearized body spatial velocity prediction using live articulated effective inertia."""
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
            dp_l = dp_l + prox_mass[i] * (wp.spatial_top(v_k_curr) - wp.spatial_top(v_k_base[i]))
        dv_l = (1.0 / m_eff) * dp_l

    dv_a = wp.vec3(0.0, 0.0, 0.0)
    if wp.trace(body_inv_inertia[i]) > 0.0 and I_tot > 0.0:
        I_eff = wp.max(I_tot, body_eff_inertia_scalar[g] + prox_inertia[i]) if g >= 0 else I_tot
        dp_a = dt * (wp.spatial_bottom(f_curr[i]) - wp.spatial_bottom(f_base[i]))
        if prox_inertia[i] > 0.0:
            dp_a = dp_a + prox_inertia[i] * (wp.spatial_bottom(v_k_curr) - wp.spatial_bottom(v_k_base[i]))
        dv_a = (1.0 / I_eff) * dp_a

    v_new = wp.spatial_vector(wp.spatial_top(v_base[i]) + dv_l, wp.spatial_bottom(v_base[i]) + dv_a)
    v_out[i] = v_new
    if update_v_k != 0:
        v_k_out[i] = v_new
