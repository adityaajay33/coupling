# coupling (`fast_admm`)

**Drop-in fast ADMM multi-solver physics coupling for unmodified [NVIDIA Newton](https://github.com/newton-physics/newton).**

No fork, no patch files, and zero persistent cross-step state: `FastSolverCoupledADMM` subclasses Newton's `SolverCoupledADMM` directly in two small modules (`fast_admm/kernels.py` and `fast_admm/solver.py`) to cut coupled simulation time by **~2×–3.7×** and particle-contact VRAM by **~40×**.

---

## Drop-In Usage (1-Line Swap on Unmodified Newton)

```bash
pip install -e .
```

```python
# Drop-in replacement for newton.solvers.experimental.coupled.SolverCoupledADMM
from fast_admm import FastSolverCoupledADMM

solver = FastSolverCoupledADMM(
    model=model,
    entries=entries,
    coupling=FastSolverCoupledADMM.Config(
        iterations=2,
        rho=200.0,
        gamma=0.001,
        subspace_draft_iterations=8,   # stateless linearized interface draft between exact passes
        contact_max_per_particle=16,   # optional O(N) cap on RP/PP contact slots (None = full Cartesian)
        contact_pairs=FastSolverCoupledADMM.auto_detect_contact_pairs(entries),
    ),
)
```

---

## High-Level Idea: Existing ADMM vs. `FastSolverCoupledADMM`

### Existing `SolverCoupledADMM.step()`
```python
# 1. Contact refresh: allocates O(N_a * N_b) slots + linear scans previous frame for warm-start
snapshot_all_slots(capacity = N_a * N_b)
reset_all_slots(capacity = N_a * N_b)
for each new contact (a, b):
    lambda[i] = linear_scan(prev_slots, (a, b))          # O(active * capacity)

# 2. Outer ADMM loop: runs BOTH full nonlinear solvers 5-12 times per step
for k in range(5..12):
    v_new = full_solver.step(state_0, f, dt)             # solves ALL body/particle DOFs
    Jv, u, lambda = update_duals(v_new)
```

### `FastSolverCoupledADMM.step()`
```python
# 1. O(1) GPU hash warm-start + active-prefix clear + lazy candidate allocation
hash_table.insert_only(active_contacts_from_prev_step)   # uint64 key = (a << 32) | b
clear_only(active_prefix)                                # O(active), not O(N_a * N_b)
for each new contact (a, b):
    lambda[i] = hash_table.lookup(a, b)                  # O(1) lookup, exact same math

# 2. Only 2 exact full-solver passes with a cheap linearized interface loop in between
for k in range(2):
    v_new = full_solver.step(state_0, f, dt)             # exact Pass 0 (anchor) & Pass 1 (verify)
    Jv, u, lambda = update_duals(v_new)

    if k + 1 < iters:
        for d in range(8):                               # microseconds; only DOFs with df != 0 move
            f_d = scatter_coupling_forces(lambda, u, Jv)
            dp  = dt * (f_d - f_base) + M_p * (v_d - v_k_base)
            v_d = v_base + (1 / M_eff) * dp              # live articulated effective inertia
            Jv, u, lambda = update_duals(v_d)
```

### Why It Works
1. **Local interface drafting (stateless diagonal Delassus proxy):**
   Between Pass 0 (exact anchor) and Pass 1 (exact verification), each sub-solver's velocity response to an interface impulse change $\Delta p = \Delta t\,\Delta f + M_p\,\Delta v_k$ is approximated linearly by $\Delta v = M_{\text{eff}}^{-1} \Delta p$, using Newton's live proximal-lumped articulated `body_effective_mass` and `view.particle_mass`.
   - Every DOF outside the active contact/attachment region has $\Delta f = 0 \implies \Delta v = 0$.
   - Kinematic bodies/particles, inactive particles, and locked-rotation bodies remain strictly fixed.
   - Reduced-coordinate solvers (`SolverMuJoCo`, `SolverFeatherstone`, `SolverSteel`) preserve their exact pass-$k$ `body_qd_k` anchor so proximal shifts remain consistent with `joint_qd_k`.
   - Pass 1 is still a full, unmodified nonlinear solve from the real physics engines.
2. **Sparse GPU hash dual warm-starting + lazy candidates:**
   Reuses Newton's `newton._src.geometry.hashtable` (`wp.uint64` keys, `_hashtable_hash`, `HASHTABLE_EMPTY_KEY`) to snapshot and clear only the active contact prefix, skips dead $N_a \times N_b$ proximal candidate arrays whenever `gamma == 0` or both entries support dynamic inertial refresh (XPBD/VBD), and adds an optional `contact_max_per_particle` cap (`None` by default for full backwards compatibility).

---

## Benchmarks on Unmodified Upstream Newton

Measured on **NVIDIA RTX PRO 4000 Blackwell** (Warp 1.19.0, CUDA 13.4, `mujoco_warp` 4.1.0) against completely unmodified `newton-physics/newton` (`b5d96db`), via [`scripts/bench_fast_admm.py`](scripts/bench_fast_admm.py):

| Benchmark (Unmodified Newton) | Stock low-iter | Stock default | `FastSolverCoupledADMM` | Outcome |
| --- | ---: | ---: | ---: | --- |
| Franka FR3 `vbd-cable` (405 frames, `w=1`) | `i=2`: `0.0%` (`134 mm` drop, `20.47 ms`) | `i=5`: `100.0%` (`0 mm`, `44.98 ms`) | **`i=2, d=8`: `100.0%` (`1 mm`, `22.61 ms`)** | **0% -> 100% success**, **1.99× faster** than default |
| Franka FR3 `xpbd-chain` (405 frames, `w=1`) | `i=2`: `0.0%` (`128 mm` drop, `19.52 ms`) | `i=5`: `100.0%` (`1 mm`, `42.71 ms`) | **`i=2, d=8`: `100.0%` (`5 mm`, `21.75 ms`)** | **0% -> 100% success**, **1.96× faster** than default |
| `example_admm_contact_solver` (120 frames, CUDA graph) | `i=2`: `-15.6 mm` gap (`1.776 ms`) | `i=12`: `-0.8 mm` gap (`8.780 ms`) | **`i=2, d=8`: `-1.4 mm` gap (`2.393 ms`)** | **11.1× less penetration** than `i=2`, **3.67× faster** than `i=12` |
| RP+PP Scaling (`N = 576`, CUDA graph) | `82,944` slots, `15.07 MB`, `0.622 ms` | — | **`4,608` slots, `1.54 MB`, `0.550 ms`** (`cap=16`) | **9.8× less VRAM**, **1.13× faster** |
| RP+PP Scaling (`N = 1,024`, CUDA graph) | `262,144` slots, `46.84 MB`, `0.734 ms` | — | **`8,192` slots, `2.33 MB`, `0.562 ms`** (`cap=16`) | **20.1× less VRAM**, **1.31× faster** |
| RP+PP Scaling (`N = 2,304`, CUDA graph) | `1,327,104` slots, `234.65 MB`, `1.286 ms` | — | **`18,432` slots, `5.87 MB`, `0.583 ms`** (`cap=16`) | **40.0× less VRAM**, **2.21× faster** |

### Known Limitations
- Because drafting is intentionally **stateless** (no cross-step secant compliance memory), it uses each solver's live lumped inertial mass `1 / M_eff`. On very stiff elastic cloth under high proximal damping (`gamma >= 0.2`) and `iterations >= 3`, `1 / M_eff` ignores internal elastic triangle stiffness; stick to `iterations=2` for drafting or pair with an exact diagonal stiffness estimate in `coupling_eval_effective_mass`.
- Setting `contact_max_per_particle` below the peak concurrent contacts per particle in a dense scene drops overflow contacts (clamped via `active_count_max`); leave it as `None` when unbounded Cartesian capacity is needed.

---

## Reproducing Tests & Benchmarks

Requires NVIDIA Warp and unmodified `newton-physics/newton` on `PYTHONPATH`:

```bash
# Run standalone unit + CUDA graph tests against unmodified Newton (8/8 passing)
PYTHONPATH=.:/path/to/newton python -m unittest tests.test_fast_admm -v

# Reproduce Franka, ADMM contact, and RP+PP scaling benchmarks on unmodified Newton
PYTHONPATH=.:/path/to/newton PYTHONHASHSEED=0 python scripts/bench_fast_admm.py --suite franka --payload-kind vbd-cable --iters 2 --fast --draft 8
PYTHONPATH=.:/path/to/newton python scripts/bench_fast_admm.py --suite contact
PYTHONPATH=.:/path/to/newton python scripts/bench_fast_admm.py --suite scaling
```

---

## Repository Layout

- [`fast_admm/`](fast_admm/) — Standalone, stateless drop-in package (`FastSolverCoupledADMM`) for unmodified Newton:
  - [`fast_admm/kernels.py`](fast_admm/kernels.py) — O(1) `wp.uint64` hash dual cache kernels + stateless linearized interface draft kernels.
  - [`fast_admm/solver.py`](fast_admm/solver.py) — `FastSolverCoupledADMM(SolverCoupledADMM)` drop-in subclass.
- [`tests/test_fast_admm.py`](tests/test_fast_admm.py) — Unit & CUDA-graph tests verified directly on unmodified upstream Newton.
- [`scripts/bench_fast_admm.py`](scripts/bench_fast_admm.py) — Reproducible side-by-side benchmarks (`SolverCoupledADMM` vs. `FastSolverCoupledADMM`).
- [`RESEARCH.md`](RESEARCH.md), [`results.tsv`](results.tsv), [`coupling/`](coupling/), [`patches/`](patches/) — Earlier exploratory research tracks (A–D), ablations (including cross-step secant compliance and what failed), and upstream patch experiments.
