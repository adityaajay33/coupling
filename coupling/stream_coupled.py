"""Concurrent Multi-Stream CUDA Graph DAG execution & Dual-Graph Active-Interface Dispatch for Newton ADMM."""

from __future__ import annotations

import warp as wp
from newton._src.solvers.coupled.solver_coupled import _copy_state

from coupling.subspace_kv_cache import SpeculativeSubspaceADMM


@wp.kernel(enable_backward=False)
def _sum_active_counts_kernel(count_a: wp.array[int], total: wp.array[int]):
    wp.atomic_add(total, 0, count_a[0])


class ConcurrentSpeculativeADMM(SpeculativeSubspaceADMM):
    """Combines Track A (Dual KV Cache) + Track B (Speculative Subspace KV) + Track D (Concurrent CUDA Streams).

    Set ``speculative=False`` to benchmark concurrent multi-stream execution on full-iteration ADMM alone.
    """

    def __init__(
        self,
        model,
        entries,
        coupling,
        *,
        concurrent_streams: bool = True,
        speculative: bool = True,
        draft_iters: int = 8,
        verify_rounds: int = 1,
        learn_secant: bool = True,
        secant_alpha: float = 0.5,
        init_scale: float = 1.0,
        contacts_per_particle: int = 16,
        ttl: int = 1,
        fuse_dual: bool = True,
    ) -> None:
        self._concurrent_streams = bool(concurrent_streams)
        self._speculative = bool(speculative)
        super().__init__(
            model=model,
            entries=entries,
            coupling=coupling,
            draft_iters=draft_iters,
            verify_rounds=verify_rounds,
            learn_secant=learn_secant,
            secant_alpha=secant_alpha,
            init_scale=init_scale,
            contacts_per_particle=contacts_per_particle,
            ttl=ttl,
            fuse_dual=fuse_dual,
        )
        dev = self.model.device
        if self._concurrent_streams and dev.is_cuda and len(self._entries) > 1:
            self._fork_event = wp.Event(device=dev, enable_timing=False)
            self._entry_streams = [wp.Stream(device=dev) for _ in self._entries]
            self._entry_done_events = [wp.Event(device=dev, enable_timing=False) for _ in self._entries]
        else:
            self._fork_event = None
            self._entry_streams = []
            self._entry_done_events = []
        self._active_contact_total = wp.zeros(1, dtype=int, device=dev)

    def _step_all_entries(self, control, contacts, dt: float) -> None:
        if not self._entry_streams:
            super()._step_all_entries(control, contacts, dt)
            return

        main_stream = wp.get_stream(self.model.device)
        main_stream.record_event(self._fork_event)
        for entry, stream, done_ev in zip(self._entries.values(), self._entry_streams, self._entry_done_events, strict=True):
            stream.wait_event(self._fork_event)
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                self._step_entry(entry, control, contacts, dt)
            stream.record_event(done_ev)
        for done_ev in self._entry_done_events:
            main_stream.wait_event(done_ev)

    def _step_coupled(self, state_in, state_out, control, contacts, dt: float) -> None:
        if self._speculative:
            super()._step_coupled(state_in, state_out, control, contacts, dt)
            return

        # Full-iteration DualKVCacheADMM with concurrent multi-stream sub-solver stepping.
        if not self._skip_refresh:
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
        for k in range(int(self._coupling.iterations)):
            for name, entry in self._entries.items():
                self._prepare_admm_iteration_state(entry, self._admm_buffers[name], state_in, dt, iteration_restart=k > 0)
            self._accumulate_admm_forces(k, dt, refresh_jv=k == 0, initialize_contact_u=k == 0)
            for name, entry in self._entries.items():
                self._apply_admm_force_inputs(entry, self._admm_buffers[name], dt)
            self._step_all_entries(control, contacts, dt)
            for name, entry in self._entries.items():
                buf = self._admm_buffers[name]
                if buf.body_qd_k is not None:
                    wp.copy(buf.body_qd_k, entry.state_1.body_qd)
                if buf.particle_qd_k is not None:
                    wp.copy(buf.particle_qd_k, entry.state_1.particle_qd)
                if buf.joint_qd_k is not None:
                    wp.copy(buf.joint_qd_k, entry.state_1.joint_qd)
            self._update_admm_dual(k, dt)

        for group, cache in zip(self._admm_dynamic_rp_contact_groups, self._rp_kv_caches, strict=True):
            cache.store_active(group.active_count, group.particle_ids, group.shape_ids, group.W, group.lambda_)
        for group, cache in zip(self._admm_dynamic_pp_contact_groups, self._pp_kv_caches, strict=True):
            cache.store_active(group.active_count, group.particle_ids_a, group.particle_ids_b, group.W, group.lambda_)

    def step_free_pass(self, state_in, state_out, control, contacts, dt: float) -> None:
        """Single concurrent uncoupled pass used when zero cross-solver contacts are active."""
        self._distribute_state(state_in, dt=dt)
        self._step_all_entries(control, contacts, dt)
        _copy_state(state_in, state_out, copy_forces=False)
        self._reconcile_state(state_out)

    def total_active_contact_count_gpu(self) -> wp.array:
        dev = self.model.device
        self._active_contact_total.zero_()
        for group in (*self._admm_dynamic_rr_contact_groups, *self._admm_dynamic_rp_contact_groups, *self._admm_dynamic_pp_contact_groups):
            wp.launch(_sum_active_counts_kernel, dim=1, inputs=[group.active_count, self._active_contact_total], device=dev)
        return self._active_contact_total


class DualGraphADMMRunner:
    """Two-graph conditional dispatcher: replays 1-pass free graph when active contacts == 0, else coupled graph."""

    def __init__(self, scene) -> None:
        self.scene = scene
        self.free_steps = 0
        self.coupled_steps = 0
        self._parity = 0
        sol: ConcurrentSpeculativeADMM = scene.solver

        s0, s1 = scene.state_0, scene.state_1
        saved = {
            attr: getattr(s0, attr).numpy().copy()
            for attr in ("particle_q", "particle_qd", "body_q", "body_qd", "joint_q", "joint_qd")
            if getattr(s0, attr) is not None
        }

        s0.clear_forces()
        sol.step(s0, s1, scene.control, scene.contacts, scene.dt)
        sol.step_free_pass(s0, s1, scene.control, scene.contacts, scene.dt)
        sol.total_active_contact_count_gpu()
        wp.synchronize()

        for attr, val in saved.items():
            getattr(s0, attr).assign(val)
        sol.reset(s0)

        self._host_count = wp.zeros(1, dtype=int, device="cpu", pinned=True)
        self._detect_graphs, self._free_graphs, self._coupled_graphs = [], [], []
        for src, dst in ((s0, s1), (s1, s0)):
            with wp.ScopedCapture() as cap_det:
                sol._refresh_collision_contact_groups(src)
                sol.total_active_contact_count_gpu()
            with wp.ScopedCapture() as cap_free:
                src.clear_forces()
                sol.step_free_pass(src, dst, scene.control, scene.contacts, scene.dt)
            sol._skip_refresh = True
            with wp.ScopedCapture() as cap_coupl:
                src.clear_forces()
                sol.step(src, dst, scene.control, scene.contacts, scene.dt)
            sol._skip_refresh = False
            self._detect_graphs.append(cap_det.graph)
            self._free_graphs.append(cap_free.graph)
            self._coupled_graphs.append(cap_coupl.graph)

    def step(self) -> None:
        p = self._parity
        wp.capture_launch(self._detect_graphs[p])
        wp.copy(self._host_count, self.scene.solver._active_contact_total)
        wp.synchronize()
        if int(self._host_count.numpy()[0]) == 0:
            wp.capture_launch(self._free_graphs[p])
            self.free_steps += 1
        else:
            wp.capture_launch(self._coupled_graphs[p])
            self.coupled_steps += 1
        self._parity = 1 - p
        self.scene.state_0, self.scene.state_1 = self.scene.state_1, self.scene.state_0
