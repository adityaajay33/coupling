"""Sliding-Window Anderson/IQN-ILS KV History Accelerator & Temporal Force Predictor for SolverCoupledProxy."""

from __future__ import annotations

from typing import Any

import warp as wp
from newton._src.solvers.coupled.solver_coupled_proxy import SolverCoupledProxy

_MAX_M = wp.constant(4)


@wp.kernel(enable_backward=False)
def _anderson_append_kv_kernel(
    proxy_ids: wp.array[int],
    f_in: wp.array[Any],
    f_out: wp.array[Any],
    f_in_prev: wp.array[Any],
    r_prev: wp.array[Any],
    has_prev: wp.array[int],
    head: wp.array[int],
    stride: int,
    V_keys: wp.array[Any],
    U_vals: wp.array[Any],
):
    """Store secant KV pair (Key = dr = r - r_prev, Value = du = f_in - f_in_prev) in ring slot."""
    i = wp.tid()
    gid = proxy_ids[i]
    fi = f_in[i]
    r = f_out[gid] - fi
    if has_prev[0] != 0:
        slot = head[0] * stride + i
        V_keys[slot] = r - r_prev[i]
        U_vals[slot] = fi - f_in_prev[i]
    f_in_prev[i] = fi
    r_prev[i] = r


@wp.kernel(enable_backward=False)
def _anderson_advance_ring_kernel(has_prev: wp.array[int], head: wp.array[int], count: wp.array[int], window_m: int):
    if has_prev[0] != 0:
        head[0] = (head[0] + 1) % window_m
        if count[0] < window_m:
            count[0] = count[0] + 1
    else:
        has_prev[0] = 1


@wp.kernel(enable_backward=False)
def _anderson_gram_rhs_kernel(
    proxy_ids: wp.array[int],
    f_in: wp.array[Any],
    f_out: wp.array[Any],
    V_keys: wp.array[Any],
    count: wp.array[int],
    stride: int,
    gram: wp.array[float],
    rhs: wp.array[float],
):
    """Accumulate m x m Gram matrix G = V^T V and RHS b = V^T r on GPU."""
    i = wp.tid()
    c = count[0]
    if c <= 0:
        return
    r = f_out[proxy_ids[i]] - f_in[i]
    for a in range(_MAX_M):
        if a >= c:
            break
        va = V_keys[a * stride + i]
        wp.atomic_add(rhs, a, wp.dot(va, r))
        for b in range(a, _MAX_M):
            if b >= c:
                break
            vb = V_keys[b * stride + i]
            d = wp.dot(va, vb)
            wp.atomic_add(gram, a * 4 + b, d)
            if b != a:
                wp.atomic_add(gram, b * 4 + a, d)


@wp.kernel(enable_backward=False)
def _anderson_solve_4x4_kernel(
    count: wp.array[int],
    reg: float,
    gram: wp.array[float],
    rhs: wp.array[float],
    gamma: wp.array[float],
):
    """Solve regularized (G + reg*D) gamma = rhs in registers via wp.mat44 inverse."""
    c = count[0]
    if c <= 0:
        for j in range(4):
            gamma[j] = 0.0
        return

    max_diag = float(0.0)
    for j in range(4):
        if j < c:
            max_diag = wp.max(max_diag, wp.abs(gram[j * 4 + j]))
    if max_diag <= 1.0e-18:
        for j in range(4):
            gamma[j] = 0.0
        return

    eps = reg * max_diag + 1.0e-12
    A = wp.mat44(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    b = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for r in range(4):
        if r < c:
            b[r] = rhs[r]
            for col in range(4):
                if col < c:
                    val = gram[r * 4 + col]
                    if r == col:
                        val = val + wp.max(reg * val, eps)
                    A[r, col] = val

    sol = wp.inverse(A) * b
    ok = int(1)
    for j in range(4):
        if not wp.isfinite(sol[j]) or wp.abs(sol[j]) > 50.0:
            ok = 0
    for j in range(4):
        gamma[j] = sol[j] if (ok == 1 and j < c) else 0.0


@wp.kernel(enable_backward=False)
def _anderson_blend_kernel(
    proxy_ids: wp.array[int],
    f_in: wp.array[Any],
    V_keys: wp.array[Any],
    U_vals: wp.array[Any],
    count: wp.array[int],
    gamma: wp.array[float],
    omega0: float,
    stride: int,
    f_out: wp.array[Any],
):
    """Apply f_next = f_in + omega0 * r - sum_j gamma_j * (U_j + omega0 * V_j)."""
    i = wp.tid()
    gid = proxy_ids[i]
    fi = f_in[i]
    r = f_out[gid] - fi
    f_next = fi + omega0 * r
    c = count[0]
    for j in range(_MAX_M):
        if j >= c:
            break
        slot = j * stride + i
        f_next = f_next - gamma[j] * (U_vals[slot] + omega0 * V_keys[slot])
    f_out[gid] = f_next


@wp.kernel(enable_backward=False)
def _temporal_predict_kernel(
    proxy_ids: wp.array[int],
    f_prev1: wp.array[Any],
    f_prev2: wp.array[Any],
    has_two: wp.array[int],
    beta: float,
    f_out: wp.array[Any],
):
    """Direction-aligned temporal KV predictor: f_pred = f_{n-1} + beta * (f_{n-1} - f_{n-2})."""
    i = wp.tid()
    if has_two[0] < 2:
        return
    f1 = f_prev1[i]
    f2 = f_prev2[i]
    # Guard against step-function impact overshoot: only extrapolate aligned, bounded trends.
    if wp.dot(f1, f2) > 0.0:
        df = f1 - f2
        if wp.dot(df, df) <= wp.dot(f1, f1):
            f_out[proxy_ids[i]] = f1 + beta * df


@wp.kernel(enable_backward=False)
def _temporal_shift_kernel(
    proxy_ids: wp.array[int],
    f_curr: wp.array[Any],
    f_prev1: wp.array[Any],
    f_prev2: wp.array[Any],
):
    i = wp.tid()
    f_prev2[i] = f_prev1[i]
    f_prev1[i] = f_curr[proxy_ids[i]]


@wp.kernel(enable_backward=False)
def _inc_capped_kernel(counter: wp.array[int], cap: int):
    if counter[0] < cap:
        counter[0] = counter[0] + 1


for _dtype in (wp.vec3, wp.spatial_vector):
    wp.overload(
        _anderson_append_kv_kernel,
        {"f_in": wp.array[_dtype], "f_out": wp.array[_dtype], "f_in_prev": wp.array[_dtype], "r_prev": wp.array[_dtype], "V_keys": wp.array[_dtype], "U_vals": wp.array[_dtype]},
    )
    wp.overload(_anderson_gram_rhs_kernel, {"f_in": wp.array[_dtype], "f_out": wp.array[_dtype], "V_keys": wp.array[_dtype]})
    wp.overload(_anderson_blend_kernel, {"f_in": wp.array[_dtype], "V_keys": wp.array[_dtype], "U_vals": wp.array[_dtype], "f_out": wp.array[_dtype]})
    wp.overload(_temporal_predict_kernel, {"f_prev1": wp.array[_dtype], "f_prev2": wp.array[_dtype], "f_out": wp.array[_dtype]})
    wp.overload(_temporal_shift_kernel, {"f_curr": wp.array[_dtype], "f_prev1": wp.array[_dtype], "f_prev2": wp.array[_dtype]})


class AndersonKVCache:
    """GPU-resident sliding-window Anderson / IQN-ILS KV history cache (m <= 4)."""

    def __init__(self, proxy_count: int, dtype, device, *, window_m: int = 4, omega0: float = 0.5, reg: float = 1e-3) -> None:
        self.proxy_count = int(proxy_count)
        self.dtype = dtype
        self.device = device
        self.window_m = min(int(window_m), 4)
        self.omega0 = float(omega0)
        self.reg = float(reg)
        self.V_keys = wp.zeros(self.window_m * self.proxy_count, dtype=dtype, device=device)
        self.U_vals = wp.zeros(self.window_m * self.proxy_count, dtype=dtype, device=device)
        self.f_in_prev = wp.zeros(self.proxy_count, dtype=dtype, device=device)
        self.r_prev = wp.zeros(self.proxy_count, dtype=dtype, device=device)
        self.has_prev = wp.zeros(1, dtype=int, device=device)
        self.head = wp.zeros(1, dtype=int, device=device)
        self.count = wp.zeros(1, dtype=int, device=device)
        self.gram = wp.zeros(16, dtype=float, device=device)
        self.rhs = wp.zeros(4, dtype=float, device=device)
        self.gamma = wp.zeros(4, dtype=float, device=device)

    def clear(self) -> None:
        self.has_prev.zero_()
        self.head.zero_()
        self.count.zero_()

    def begin_step(self) -> None:
        """Prevent finite differences across distinct timesteps while keeping the KV ring buffer."""
        self.has_prev.zero_()

    def step(self, proxy_ids: wp.array, f_in: wp.array, f_out: wp.array) -> None:
        dev = self.device
        wp.launch(
            _anderson_append_kv_kernel,
            dim=self.proxy_count,
            inputs=[proxy_ids, f_in, f_out, self.f_in_prev, self.r_prev, self.has_prev, self.head, self.proxy_count, self.V_keys, self.U_vals],
            device=dev,
        )
        wp.launch(_anderson_advance_ring_kernel, dim=1, inputs=[self.has_prev, self.head, self.count, self.window_m], device=dev)
        self.gram.zero_()
        self.rhs.zero_()
        wp.launch(
            _anderson_gram_rhs_kernel,
            dim=self.proxy_count,
            inputs=[proxy_ids, f_in, f_out, self.V_keys, self.count, self.proxy_count, self.gram, self.rhs],
            device=dev,
        )
        wp.launch(_anderson_solve_4x4_kernel, dim=1, inputs=[self.count, self.reg, self.gram, self.rhs, self.gamma], device=dev)
        wp.launch(
            _anderson_blend_kernel,
            dim=self.proxy_count,
            inputs=[proxy_ids, f_in, self.V_keys, self.U_vals, self.count, self.gamma, self.omega0, self.proxy_count, f_out],
            device=dev,
        )


class ProxyKVAccelerated(SolverCoupledProxy):
    """SolverCoupledProxy with Sliding-Window Anderson/IQN-ILS KV Cache and Temporal Force Predictor."""

    def __init__(
        self,
        model,
        entries,
        coupling,
        *,
        window_m: int = 4,
        omega0: float = 0.5,
        reg: float = 1e-3,
        pred_beta: float = 0.0,
        persist_across_steps: bool = True,
        use_anderson: bool = True,
    ) -> None:
        self._window_m = int(window_m)
        self._omega0 = float(omega0)
        self._reg = float(reg)
        self._pred_beta = float(pred_beta)
        self._persist_across_steps = bool(persist_across_steps)
        self._use_anderson = bool(use_anderson)
        self._anderson_caches: dict[int, AndersonKVCache] = {}
        self._temporal_state: dict[int, tuple[wp.array, wp.array, wp.array]] = {}
        super().__init__(model=model, entries=entries, coupling=coupling)

    def _after_entry_states_created(self) -> None:
        super()._after_entry_states_created()
        dev = self.model.device
        for group, dtype in ((self._proxy_mappings, wp.spatial_vector), (self._proxy_particle_mappings, wp.vec3)):
            for mapping in group:
                n = mapping.proxy_ids_global.shape[0]
                if mapping.coupling_forces_previous is None:
                    mapping.coupling_forces_previous = wp.zeros(n, dtype=dtype, device=dev)
                if self._use_anderson:
                    self._anderson_caches[id(mapping)] = AndersonKVCache(
                        n, dtype, dev, window_m=self._window_m, omega0=self._omega0, reg=self._reg
                    )
                if self._pred_beta > 0.0:
                    self._temporal_state[id(mapping)] = (
                        wp.zeros(n, dtype=dtype, device=dev),
                        wp.zeros(n, dtype=dtype, device=dev),
                        wp.zeros(1, dtype=int, device=dev),
                    )

    def _blend_proxy_feedback(self, proxy) -> None:
        cache = self._anderson_caches.get(id(proxy))
        if cache is None:
            super()._blend_proxy_feedback(proxy)
            return
        cache.step(proxy.proxy_ids_global, proxy.coupling_forces_previous, proxy.coupling_forces)

    def _step_coupled(self, state_in, state_out, control, contacts, dt: float) -> None:
        dev = self.model.device
        if not self._persist_across_steps:
            for cache in self._anderson_caches.values():
                cache.clear()
        elif int(self._coupling.iterations) > 1:
            # Keep ring buffer KV secants from previous steps, but never form dH across step boundaries.
            for cache in self._anderson_caches.values():
                cache.begin_step()
        if self._pred_beta > 0.0:
            for mapping in (*self._proxy_mappings, *self._proxy_particle_mappings):
                f1, f2, cnt = self._temporal_state[id(mapping)]
                wp.launch(
                    _temporal_predict_kernel,
                    dim=mapping.proxy_ids_global.shape[0],
                    inputs=[mapping.proxy_ids_global, f1, f2, cnt, self._pred_beta, mapping.coupling_forces],
                    device=dev,
                )
        super()._step_coupled(state_in, state_out, control, contacts, dt)
        if self._pred_beta > 0.0:
            for mapping in (*self._proxy_mappings, *self._proxy_particle_mappings):
                f1, f2, cnt = self._temporal_state[id(mapping)]
                wp.launch(
                    _temporal_shift_kernel,
                    dim=mapping.proxy_ids_global.shape[0],
                    inputs=[mapping.proxy_ids_global, mapping.coupling_forces, f1, f2],
                    device=dev,
                )
                wp.launch(_inc_capped_kernel, dim=1, inputs=[cnt, 2], device=dev)

    def _reset_coupling_state(self, state, *, world_mask=None, flags=None) -> None:
        super()._reset_coupling_state(state, world_mask=world_mask, flags=flags)
        if world_mask is None:
            for cache in self._anderson_caches.values():
                cache.clear()
            for f1, f2, cnt in self._temporal_state.values():
                f1.zero_()
                f2.zero_()
                cnt.zero_()
