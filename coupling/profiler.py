"""CUDA-event phase profiler and graph-capture benchmarker for Newton coupled solvers."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager

import warp as wp

_ADMM_HOOKS = {
    "_distribute_state": "distribute",
    "_refresh_collision_contact_groups": "collision_fill",
    "_refresh_admm_proximal_masks": "proximal_refresh",
    "_refresh_admm_proximal_view_overrides": "proximal_refresh",
    "_admm_begin_step": "admm_prep",
    "_prepare_admm_iteration_state": "admm_prep",
    "_accumulate_admm_forces": "admm_forces",
    "_apply_admm_force_inputs": "admm_forces",
    "_step_entry": "subsolver_step",
    "_update_admm_dual": "admm_dual",
    "_reconcile_state": "reconcile",
}

_PROXY_HOOKS = {
    "_distribute_state": "distribute",
    "_stash_proxy_feedback": "proxy_sync_blend",
    "_blend_proxy_feedback": "proxy_sync_blend",
    "_proxy_collision_contacts": "collision_fill",
    "_step_entry": "subsolver_step",
    "_reconcile_state": "reconcile",
}


@contextmanager
def _instrument_phases(solver, hook_map: dict[str, str], events: list[tuple[str, wp.Event, wp.Event]]):
    originals = {}
    for method_name, phase in hook_map.items():
        if not hasattr(solver, method_name):
            continue
        orig = getattr(solver, method_name)
        originals[method_name] = orig

        def make_wrapped(fn, tag):
            def wrapped(*args, **kwargs):
                e0 = wp.Event(enable_timing=True)
                e1 = wp.Event(enable_timing=True)
                wp.record_event(e0)
                out = fn(*args, **kwargs)
                wp.record_event(e1)
                events.append((tag, e0, e1))
                return out

            return wrapped

        setattr(solver, method_name, make_wrapped(orig, phase))
    try:
        yield
    finally:
        for method_name, orig in originals.items():
            setattr(solver, method_name, orig)


def _step_once(scene):
    scene.state_0.clear_forces()
    if scene.collide_outer:
        scene.collision_pipeline.collide(scene.state_0, scene.contacts)
    scene.solver.step(scene.state_0, scene.state_1, scene.control, scene.contacts, scene.dt)
    scene.state_0, scene.state_1 = scene.state_1, scene.state_0


def profile_coupled_solver(scene, *, warmup: int = 5, steps: int = 20, measure_graph: bool = False) -> dict:
    """Measure per-step GPU phase timings (ms) and optional CUDA graph step time."""
    for _ in range(warmup):
        _step_once(scene)
    wp.synchronize()

    hooks = _ADMM_HOOKS if hasattr(scene.solver, "_admm_buffers") else _PROXY_HOOKS
    phase_events: list[tuple[str, wp.Event, wp.Event]] = []
    step_events: list[tuple[wp.Event, wp.Event]] = []

    with _instrument_phases(scene.solver, hooks, phase_events):
        for _ in range(steps):
            s0 = wp.Event(enable_timing=True)
            s1 = wp.Event(enable_timing=True)
            wp.record_event(s0)
            _step_once(scene)
            wp.record_event(s1)
            step_events.append((s0, s1))

    wp.synchronize()
    total_ms = sum(wp.get_event_elapsed_time(s0, s1) for s0, s1 in step_events) / steps
    totals = defaultdict(float)
    for tag, e0, e1 in phase_events:
        totals[tag] += wp.get_event_elapsed_time(e0, e1) / steps
    phases_ms = dict(totals)
    subsolver_ms = phases_ms.get("subsolver_step", 0.0)
    coupling_ms = max(0.0, total_ms - subsolver_ms)

    graph_ms = None
    if measure_graph and wp.get_device().is_cuda:
        # Capture 2 steps so ping-pong state swap returns cleanly to original buffers.
        with wp.ScopedCapture() as cap:
            _step_once(scene)
            _step_once(scene)
        wp.synchronize()
        g0 = wp.Event(enable_timing=True)
        g1 = wp.Event(enable_timing=True)
        n_pairs = max(1, steps // 2)
        wp.record_event(g0)
        for _ in range(n_pairs):
            wp.capture_launch(cap.graph)
        wp.record_event(g1)
        wp.synchronize()
        graph_ms = wp.get_event_elapsed_time(g0, g1) / (2 * n_pairs)

    return {
        "total_step_ms": total_ms,
        "graph_step_ms": graph_ms,
        "subsolver_ms": subsolver_ms,
        "coupling_ms": coupling_ms,
        "phases_ms": phases_ms,
        "vram_mb": scene.vram_mb,
    }
