# Systems-Level Multi-Solver Physics Coupling Research on NVIDIA Newton

This report documents a systematic, fail-fast auto-research investigation into **where GPU time and VRAM actually go** inside NVIDIA Newton's multi-solver coupling engine (`newton/_src/solvers/coupled/`), and which **LLM-serving / GPU-systems ideas** (PagedAttention, hash-indexed KV caches, speculative prefill/decode/verify, sliding-window KV history, concurrent CUDA Graph DAGs, and conditional dual-graph dispatch) translate into real pure-GPU wins vs. where they fail due to contact mechanics.

All experiments were executed on an **NVIDIA RTX PRO 4000 Blackwell (`sm_120`, 23 GiB, Warp 1.19.0, CUDA 13.4)** against Newton commit `b5d96db`, with every optimization required to be **100% CUDA-graph-capturable** and gated by quantitative trajectory/invariant fidelity against high-iteration references.

---

## 1. Architectural Audit of Newton's Coupling Engine

Newton (`newton.solvers.experimental.coupled`) provides three coupling architectures over a shared `Model` and per-solver `ModelView` overlays:

1. **Sequential / One-Way (`SolverCoupled`)**: Distributes `state_in`, steps each sub-solver once in order, and reconciles owned rows into `state_out`.
2. **Lagged / Staggered Proxy Coupling (`SolverCoupledProxy`)**: Exposes bodies/particles from `src` as virtual proxies in `dst`, rewinds prior feedback + gravity, steps `dst`, harvests momentum/contact wrenches (`coupling_harvest_proxy_*`), and applies fixed or global-scalar Aitken relaxation across `iterations` passes.
3. **Linearized ADMM Coupling (`SolverCoupledADMM`)**: Runs `iterations` passes of linearized ADMM over cross-solver joints, particle-body attachments, and dynamically detected rigid-rigid (`RR`), rigid-particle (`RP`), and particle-particle (`PP`) contacts.

### Baseline GPU Profiling Findings (Why Stock Coupling Is Slow)

Profiling four real multi-physics benchmarks (`admm_contacts`, `admm_cloth_attach`, `proxy_cloth_bed`, `proxy_vbd_mpm`) revealed four concrete bottlenecks:

1. **7×–33× Eager vs. CUDA Graph Gap**: Stock Newton launches hundreds of tiny sequential Warp kernels per coupled step (`admm_cloth_d28`: `63.2 ms` eager vs. `1.89 ms` CUDA graph). Any optimization that breaks CUDA graph capture is a non-starter for throughput; every experiment below is measured in **pure-GPU CUDA graph time (`graph_ms`)**.
2. **Quadratic $O(N \times M)$ Static Preallocation & $O(A^2)$ Linear-Scan Warm-Start in `SolverCoupledADMM`**:
   - `_build_collision_rigid_particle_contact_groups` allocates `capacity = len(particles) * len(shapes)` and `_build_collision_particle_particle_contact_groups` allocates `capacity = len(particles_a) * len(particles_b)` across ~20 arrays, PLUS unused Cartesian `candidate_*` buffers.
   - At `N = 9,216` (`96×96` particle grid), stock Newton allocates **21.2M slots (`3,732.8 MB` VRAM)** for only ~18k active contacts (<0.1% occupancy) and launches 21.2M idle threads on every ADMM kernel in every iteration!
   - `contact_rp_fill_from_soft_contacts_kernel` and `contact_pp_fill_from_particle_contacts_kernel` warm-start duals via an $O(A^2)$ linear scan (`for j in range(capacity): if prev_a[j] == pa and prev_b[j] == pb:`), taking **`4.93 ms`** just for contact fill at `N = 9,216`.
3. **Linear Sub-Solver Multiplication Across Coupling Iterations**: Inside CUDA graphs, re-running full sub-solvers `6–12×` per step (`ADMM`) or `3–4×` per step (`Proxy` VBD-MPM: `4.37 ms -> 13.80 ms`) accounts for **85–95% of GPU time**.
4. **Serialized Low-Occupancy Sub-Solvers & Wasted Free-Flight Passes**: `SolverCoupledADMM` executes independent primal sub-solvers serially on Stream 0 despite 100% mathematical independence within an ADMM iteration, and executes all `K` iterations even when `active_count == 0`.

---

## 2. Auto-Research Loop: Hypotheses, Results, and Failure Diagnoses

### Track A — Paged Capacity & Lock-Free GPU Hash Dual KV Cache (`coupling/dual_kv_cache.py`)

**LLM Systems Analogue**: *PagedAttention (bounded active allocation) + Hash-Indexed Prefix Cache + Lazy Reset.*

- **Exp A1 (`DualKVCacheADMM`, `ttl=1`, `contacts_per_particle=16`) — KEEP**
  - Replaces Cartesian $O(N^2)$ buffers with bounded active capacity (`16 * N_a`), drops `snapshot` + `reset` kernels over empty padding, and replaces the $O(A^2)$ linear scan with a lock-free `wp.atomic_cas` open-addressed GPU ring hash table (`Key = pack64(a, b) -> Value = (W, lambda)`).
  - **Scaling results (12-iter dense checkerboard ADMM, CUDA graph)**:
    | Scale (`N`) | Stock Graph | A1 Graph | Fill Speedup | Stock VRAM | A1 VRAM | VRAM Ratio |
    |---|---:|---:|---:|---:|---:|---:|
    | `n=24` (`576`) | `7.820 ms` | `7.560 ms` (`1.03×`) | `1.8×` (`0.169 -> 0.096 ms`) | `15.1 MB` | `2.0 MB` | **7.7×** |
    | `n=36` (`1,296`) | `8.028 ms` | `7.849 ms` (`1.02×`) | `2.5×` (`0.255 -> 0.103 ms`) | `74.7 MB` | `4.1 MB` | **18.4×** |
    | `n=48` (`2,304`) | `9.140 ms` | `8.054 ms` (`1.13×`) | `5.2×` (`0.529 -> 0.101 ms`) | `234.6 MB` | `7.5 MB` | **31.2×** |
    | `n=64` (`4,096`) | `11.581 ms` | `8.416 ms` (`1.38×`) | `11.1×` (`1.184 -> 0.107 ms`) | `739.1 MB` | `10.7 MB` | **69.2×** |
  - **Exactness**: Step-1 parity with stock `SolverCoupledADMM` is `2.70e-8` RMSE — identical to stock Newton's own run-to-run FP32 atomic variance (`2.31e-8`).
- **Exp A2 (Multi-Step TTL Retention `ttl=3..5` on Chattering Contacts) — DISCARD**
  - *Hypothesis*: Retaining cached duals across 1–3 steps of brief contact separation (`decay^age`) should warm-start re-impacting contacts faster at low ADMM iterations (`iters=3..4`).
  - *Empirical result*: On both 6-step and true 2-step airborne chatter (`iters=3`), `ttl=4, decay=0.9` gave **identical** `rmse = 0.000131` and `max_pen = 0.01556` to `ttl=1`.
  - *Root cause*: By unilateral complementarity ($\lambda \ge 0, g \ge 0, \lambda g = 0$), a contact's multiplier continuously drops to $\lambda \approx 0$ *before* liftoff. Caching across separation mostly caches zeros, unlike static LLM token embeddings.
- **Exp A3 (Fused `compute_Jv + u_update + lambda_update` Dual Kernel) — KEEP (minor)**
  - Saves `~0.06 ms` inside CUDA graphs (`8.416 -> 8.358 ms`, `1.39×` vs. stock at `n=64`) and eliminates 2 kernel launches per contact group per iteration cleanly.

---

### Track B — Speculative Subspace Response KV Cache (`coupling/subspace_kv_cache.py`)

**LLM Systems Analogue**: *KV-Cached Prefill -> Speculative Subspace Decode -> Exact Target-Model Verification.*

Instead of invoking all full sub-solvers `K = 6..12` times per timestep:
1. **Prefill**: Run 1 exact sub-solver pass per entry with warm-started ADMM force $f_{\text{base}}$ to obtain $v_{\text{base}}$.
2. **Speculative Cached Decode ($K_{\text{draft}} = 6..10$ iterations, zero sub-solver calls)**: Iterate the ADMM contact/attachment constraints purely in the interface subspace using a cached local compliance response $v^{(d+1)} = v_{\text{base}} + \frac{m_{\text{prox}}}{m_{\text{tot}}}(v_k^{(d)} - v_{k,\text{base}}) + c_i (f^{(d)} - f_{\text{base}})$.
3. **Exact Verify**: Run 1 exact sub-solver pass with the draft-converged coupling forces, guaranteeing exact internal constraints/elasticity, and update the per-entity compliance KV cache $c_i$ online from exact `(Key = Δf, Value = Δv_force)` pairs.

- **Fail-Early Diagnosis & Fix**:
  - Initial `B2_secant` had two failure modes on `admm_contacts` (`n=12` RMSE spiked from `0.00020` to `0.01103`) and `admm_cloth_d28` (`rmse = 0.00048`):
    1. **Cache Poisoning on Contact Flips**: Discontinuous internal collisions produced $\Delta f \cdot \Delta v \le 0$; clamping to `0.0` froze particles permanently in the draft loop. **Fix**: Add a **BFGS Curvature Admission Gate** ($\Delta f \cdot \Delta v > 0$ required to admit a KV update, with a `0.05 * dt/m` particle floor).
    2. **Proximal-Shift Contamination**: In proximal ADMM ($\gamma > 0$), $\Delta v$ includes $\frac{m_{\text{prox}}}{m_{\text{tot}}} \Delta v_k$. **Fix**: Subtract the proximal shift before secant projection ($\Delta v_{\text{force}} = \Delta v - \frac{m_{\text{prox}}}{m_{\text{tot}}} \Delta v_k$). This alone dropped `admm_cloth_d28` RMSE by **2.56×** (`0.000481 -> 0.000188`)!
- **Results (CUDA Graph, vs. high-iteration exact reference & equal-budget `control_stock_i2/i3`)**:
  - **`admm_contacts_n28` (ref=24, base=12)**:
    - `stock_i12`: `6.873 ms` (`1.00×`), `rmse = 0.000007`, `pen = 0.00084`
    - `control_stock_i2` (2 exact calls, no KV draft): `1.204 ms`, `rmse = 0.000399`, `pen = 0.00123`
    - **`B1_diag_d10_v1` — KEEP**: **`1.478 ms` (`4.65×`)**, `rmse = 0.000048` (**8.3× tighter** than `control_stock_i2`), `pen = 0.00084` (exact match to `stock_i12`).
    - **`B3_secant_d5_v2` — KEEP**: **`2.078 ms` (`3.31×`)**, `rmse = 0.000025` (**9.1× tighter** than `control_stock_i3`).
  - **`admm_cloth_d28` (stiff VBD cloth + rigid attachment, ref=16, base=6)**:
    - `stock_i6`: `2.263 ms` (`1.00×`), `rmse = 0.001039`, `attach_err = 22.45 mm`
    - `control_stock_i2`: `0.747 ms`, `rmse = 0.003912`, `attach_err = 82.99 mm` (**BROKEN — DISCARD**)
    - `B1_diag_d6_v1`: `0.842 ms` (`2.69×`), `rmse = 0.000592`, `attach_err = 12.94 mm`
    - **`B2_secant_d10_v1` — KEEP**: **`0.931 ms` (`2.43×`)**, **`rmse = 0.000188`** (**5.5× more accurate** than `stock_i6`, **20.8×** better than `control_stock_i2`), **`attach_err = 4.61 mm`** (**4.9× tighter** than `stock_i6`!).
- **Key Insight**: Diagonal compliance (`B1`) excels on unconstrained particle beds; online secant compliance (`B2`) dominates on elastically coupled / constrained meshes (`VBD` cloth) because it automatically learns the reduced Schur-complement compliance of the coupled mesh from black-box `(Δf, Δv)` observations.

---

### Track C — Sliding-Window Anderson/IQN-ILS KV Cache & Temporal Predictor for Proxy Coupling (`coupling/proxy_kv_accel.py`)

**LLM Systems Analogue**: *Sliding-Window KV History Cache (`m = 4`) solved in GPU registers (`wp.mat44`) + Temporal Predictor.*

- **Exp C1 (Direction-Aligned Temporal Force Predictor `f_pred = f_{n-1} + 0.5(f_{n-1} - f_{n-2})`) — DISCARD**
  - Degraded accuracy on both `proxy_cloth_bed` (`rmse 0.00173` vs. `stock_i1 0.00118`) and `proxy_vbd_mpm` (`0.00056` vs. `0.00038`) because linear extrapolation amplifies high-frequency discrete collision impulse jitter.
- **Exp C2a (Cross-Step Persistent Anderson KV `persist=True`) — DISCARD**
  - At `i=1`, differencing across consecutive timesteps mixes time evolution $\frac{\partial H}{\partial t}\Delta t$ into the fixed-point Jacobian (`rmse` 5× worse on both VBD-XPBD and VBD-MPM).
  - Even with `begin_step()` preventing cross-step finite differences (`i=2..3`), reusing secant columns from previous timesteps **hurt** (`0.000172` vs. `0.000067` at `mass_scale=0.25`) because discrete contact activation changes the active support across steps — unlike smooth CFD FSI where preCICE's cross-step reuse works.
- **Exp C2b (Within-Step Multi-Mode GPU Anderson KV `persist=False`) — KEEP (for stiff multi-mode proxy)**
  - On stiff 4:1 added-mass ratio cloth-bed coupling (`mass_scale=0.25`, `i=3`), within-step GPU Anderson (`window_m=4`, regularized `wp.mat44` inverse) beat Newton's global scalar Aitken by **3.55×** (`rmse 0.000067` vs. `0.000238`) and fixed relaxation by **2.16×** (`0.000145`).
  - Also measured outer collision cost in proxy coupling: `15.1–16.1%` of `graph_ms` (`0.20 ms` at `i=1`, `0.60 ms` at `i=3`).

**Unifying Thesis Across Tracks B & C**: Caching *smooth local physical operators* (Track B compliance $\partial v/\partial f$) transfers cleanly across timesteps even under contact switching; caching *raw cross-step force trajectories* (Track C) fails whenever contact active sets mutate.

---

### Track D — Concurrent Multi-Stream CUDA Graph DAGs & Dual-Graph Conditional Dispatch (`coupling/stream_coupled.py`)

- **Exp D1 (Concurrent Fork-Join Multi-Stream CUDA Graph DAG) — KEEP**
  - Runs independent ADMM primal sub-solvers (`drop_a || drop_b || tray` or `rigid || vbd`) on concurrent `wp.Stream`s with event fork/join captured into a single parallel CUDA Graph DAG.
  - Adds a clean **`1.07×–1.10×`** speedup on top of `A+B` (`1.988 -> 1.808 ms` at `n=64`; `0.904 -> 0.885 ms` on `admm_cloth_d28`) with exact parity (`rmse < 1e-4`). Modest overlap gain on small XPBD grids reflects Blackwell's fast grid launch queue and short (~10 µs) sub-solver kernels.
- **Exp D2 (Dual-Graph Active-Interface Conditional Dispatch) — KEEP (for sparse/approach rollouts)**
  - Captures separate `detect`, `free` (1-pass uncoupled), and `coupled` (`A+B+D1`) CUDA graphs and dispatches on `total_active_contacts > 0`.
  - On a 40-step approach + impact rollout (`n=28`, 36 free / 4 contact steps): **`4.577 ms -> 0.476 ms/step` (`9.62×` vs. stock, `2.11×` over static `A+B+D1`)**. Even with only 2/40 free steps, still beat static graph (`1.064 vs. 1.099 ms`).
- **Exp D3 (Full Combined Stack `A + B + D1` High-Scale Stress Sweep)**:
  | Scene (`N` particles) | Stock Graph | Combined `A+B+D1` | Total Speedup | Fill Speedup | Stock VRAM | Combined VRAM | VRAM Reduction |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `dense_n24` (`576`) | `7.733 ms` | `1.510 ms` | **5.12×** | `1.8×` | `15.1 MB` | `2.0 MB` | **7.5×** |
  | `dense_n48` (`2,304`) | `9.441 ms` | `1.776 ms` | **5.31×** | `5.2×` | `234.6 MB` | `7.7 MB` | **30.5×** |
  | `dense_n64` (`4,096`) | `11.584 ms` | `1.808 ms` | **6.41×** | `11.1×` | `739.1 MB` | `11.0 MB` | **67.2×** |
  | `dense_n80` (`6,400`) | `18.290 ms` | `2.046 ms` | **8.94×** | `17.8×` | `1,801.6 MB` | `18.6 MB` | **96.8×** |
  | `dense_n96` (`9,216`) | `25.273 ms` | `2.097 ms` | **12.05×** | `34.6×` | `3,732.8 MB` | `30.5 MB` | **122.2×** |
  | `admm_cloth_d28` (`841`) | `2.067 ms` | `0.885 ms` | **2.33×** | — | `0.6 MB` | `0.6 MB` | **5.5× lower RMSE** |

---

## 3. Recommended Production Design for Newton

If upstreaming these systems ideas into `newton.solvers.experimental.coupled`:
1. **Replace Cartesian contact preallocation + linear warm-start scan** in `SolverCoupledADMM` with `DualKVCache` (`ttl=1`, `contacts_per_particle` bounded capacity) — pure win, FP32-exact, prevents $O(N^2)$ OOM (>120× VRAM saved at `N=9,216`) and scales fill time $O(1)$.
2. **Add Speculative Subspace ADMM (`Prefill -> Draft -> Verify`)** as an opt-in mode (`draft_iters=8..10, verify_rounds=1`), defaulting to diagonal effective mass for free particles and proximal-decontaminated BFGS-gated secant compliance for deformable/articulated meshes — unlocks **2.3×–12× pure-GPU CUDA graph speedups** at equal or better accuracy.
3. **Fork-join multi-stream primal solves** inside CUDA graphs for heterogeneous multi-solver scenes, plus **CUDA conditional graph nodes** (zero host-sync version of `DualGraphADMMRunner` on CUDA 12.4+) to skip ADMM passes when `active_count == 0`.
4. **Upgrade `SolverCoupledProxy`'s global scalar Aitken** to within-step GPU Anderson (`window_m=4`, `persist_across_steps=False`) for stiff added-mass regimes — do **not** persist raw force secants across timesteps on discrete contact interfaces.

---

## 9. Upstream Newton Minimal Patch (`Injection 1 + Injection 2`) & Real Multiphysics Task Verification

To validate that the research wins survive inside Newton's real production solver with minimal invasiveness, we injected **Injection 1** (speculative subspace draft + optional secant inverse-inertia cache) and **Injection 2** (bounded active contact capacity + lock-free GPU hash dual warm-start) directly into `newton/_src/solvers/coupled/{admm_utils.py,solver_coupled_admm.py}` (exported as [`patches/newton_admm_kv_speculative.patch`](patches/newton_admm_kv_speculative.patch), verified `git apply --check` clean on `newton` `b5d96db`, **2 files changed, +650 / -142 lines**).

### Key Production Engineering Fixes Discovered via Fail-Fast Testing on Real MuJoCo Scenes
1. **Articulated effective inertia initialization (`SolverMuJoCo`)**: Initializing body compliance from raw link mass (`view.body_mass`) fails on fixed-base robot fingers (e.g., 15 g Franka finger links attached to a 900 N/m PD arm). Initializing from `max(view.body_mass, body_effective_mass + prox_mass)` and `max(I_s, body_effective_inertia_scalar + prox_inertia)` immediately matches articulated operational-space inertia on iteration 0.
2. **Zero-warmup CUDA graph persistence (`dt`-independent inverse inertia)**: Newton's real examples (`example_mujoco_vbd_admm_solver.py`, `example_mujoco_franka_vbd_cable_admm_solver.py`) capture CUDA graphs *before* running step 0. Lazy initialization inside `_step_coupled` gets baked into the graph and resets learned secant compliance every frame. Storing `dt`-independent effective inverse inertia initialized in `_setup_admm` / `_reset_coupling_state` makes secant learning persist across zero-warmup CUDA graphs and work under variable `dt`.
3. **Live proximal inertia clamp (eliminating grasp-onset `NaN`)**: Caching `I_raw` at `__init__` (when contacts are absent) caused `prox_inertia / I_raw >> 1` when grasp contacts suddenly activated under `gamma > 0`, blowing up to `NaN` in `secant` mode on `xpbd-chain`. Reading live `entry.view.body_inertia` (which already contains `prox_inertia`) and clamping `inv_m = min(inv_m_cached, 1 / m_tot)` mathematically guarantees `prox_inertia / I_tot < 1` and eliminates all `NaN` instabilities.
4. **Masked world reset (`world_mask`) preservation**: Snapshotting active rows from `(group.active, group.W, group.lambda_)` into the cleared hash table at the start of `_refresh_collision_contact_groups` (after `_reset_admm_history(world_mask)` zeros selected worlds) automatically preserves unselected worlds' warm-starts across resets while clearing reset worlds to `0.0`.

### Test Suite Verification (NVIDIA RTX PRO 4000 Blackwell, Warp 1.19.0, `mujoco_warp` 4.1.0)
- `newton.tests.test_admm_coupled_solver`: **29/29 PASSED (`OK`, 24.8 s)** — zero regressions across MuJoCo, VBD, XPBD, SemiImplicit, Featherstone, masked resets, friction planes, and CUDA graph capture.
- `newton.tests.test_admm_contact_projection`: **3/3 PASSED (`OK`)**.
- `tests.test_newton_patch`: **7/7 PASSED (`OK`)** — config validation, bounded capacity + lazy candidate skip, masked-world reset persistence across refresh, cloth-attachment error reduction, zero-coupling idempotence, RP+PP CUDA graph capture, and zero-warmup CUDA graph secant persistence.

### Real Multiphysics Task Results (`scripts/exp_newton_patch_benchmark.py`)

#### A. `example_mujoco_franka_vbd_cable_admm_solver.py` (Full 405-Frame 6.75 s Pick-and-Place)
Strict per-world success criteria: `test_final()` passes, payload lifts `>= 0.14 m` at lift milestone (`t = 3.25 s`), stays held `>= 0.14 m` within `0.08 m` of target at transport end (`t = 4.25 s`), and lands within `5 cm` (`succ5`) or `2 cm` (`succ2`) of target `(0.4, 0.25)` after release (`t = 6.75 s`).

| Payload & Worlds | Config | Lift (`m`) | Trans Z (`m`) | Place XY (`mm`) | **Success @5cm** | **Success @2cm** | **CUDA Graph (`ms/frame`)** | Speedup vs `i=5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `xpbd-chain` (`w=1`) | `stock_i1` | `+0.041` | `+0.002` (drop) | `212` | `0.0%` | `0.0%` | `11.93` | — |
| `xpbd-chain` (`w=1`) | `stock_i2` | `+0.178` | `+0.002` (drop) | `128` | **`0.0%`** | **`0.0%`** | `19.53` | — |
| `xpbd-chain` (`w=1`) | `stock_i3` | `+0.180` | `+0.194` | `53` | `0.0%` | `0.0%` | `27.18` | — |
| `xpbd-chain` (`w=1`) | `stock_i5_def` | `+0.181` | `+0.197` | `1` | `100.0%` | `100.0%` | `42.62` | `1.00×` |
| `xpbd-chain` (`w=1`) | **`draft_i2_d8_diag`** | **`+0.180`** | **`+0.195`** | **`3`** | **`100.0%`** | **`100.0%`** | **`21.70`** | **`1.96×`** |
| `xpbd-chain` (`w=1`) | **`draft_i2_d8_sec`** | **`+0.182`** | **`+0.199`** | **`10`** | **`100.0%`** | **`100.0%`** | **`21.77`** | **`1.96×`** |
| `xpbd-chain` (`w=1`) | `draft_i3_d8_diag` | `+0.182` | `+0.198` | `6` | `100.0%` | `100.0%` | `31.47` | `1.35×` |
| `xpbd-chain` (`w=1`) | `draft_i3_d8_sec` | `+0.168` | `+0.047` | `76` | `0.0%` | `0.0%` | `32.19` | (over-damped) |
| `vbd-cable` (`w=1`) | `stock_i1` | `+0.081` | `+0.002` (drop) | `329` | `0.0%` | `0.0%` | `12.01` | — |
| `vbd-cable` (`w=1`) | `stock_i2` | `+0.177` | `+0.002` (drop) | `131` | **`0.0%`** | **`0.0%`** | `20.44` | — |
| `vbd-cable` (`w=1`) | `stock_i3` | `+0.179` | `+0.194` | `33` | `100.0%` | `0.0%` | `28.48` | — |
| `vbd-cable` (`w=1`) | `stock_i5_def` | `+0.181` | `+0.198` | `0` | `100.0%` | `100.0%` | `45.06` | `1.00×` |
| `vbd-cable` (`w=1`) | **`draft_i2_d8_diag`** | **`+0.180`** | **`+0.194`** | **`0`** | **`100.0%`** | **`100.0%`** | **`22.53`** | **`2.00×`** |
| `vbd-cable` (`w=1`) | **`draft_i2_d8_sec`** | **`+0.182`** | **`+0.199`** | **`1`** | **`100.0%`** | **`100.0%`** | **`22.55`** | **`2.00×`** |
| `xpbd-chain` (`w=8`) | `stock_i2` | `+0.178` | `+0.003` (0/8) | `123` | **`0.0%`** | `0.0%` | `21.59` | — |
| `xpbd-chain` (`w=8`) | `stock_i5_def` | `+0.181` | `+0.197` | `7` | `100.0%` | `87.5%` | `46.97` | `1.00×` |
| `xpbd-chain` (`w=8`) | `draft_i2_d8_diag` | `+0.180` | `+0.195` | `25` | `87.5%` | `50.0%` | `23.91` | `1.96×` |
| `xpbd-chain` (`w=8`) | **`draft_i2_d8_sec`** | **`+0.182`** | **`+0.199`** | **`18`** | **`100.0%`** | `37.5%` | **`23.93`** | **`1.96×`** |
| `vbd-cable` (`w=8`) | `stock_i2` | `+0.177` | `+0.004` (0/8) | `132` | **`0.0%`** | `0.0%` | `22.26` | — |
| `vbd-cable` (`w=8`) | `stock_i5_def` | `+0.181` | `+0.198` | `0` | `100.0%` | `100.0%` | `47.61` | `1.00×` |
| `vbd-cable` (`w=8`) | **`draft_i2_d8_diag`** | **`+0.180`** | **`+0.194`** | **`0`** | **`100.0%`** | **`100.0%`** | **`24.54`** | **`1.94×`** |
| `vbd-cable` (`w=8`) | **`draft_i2_d8_sec`** | **`+0.182`** | **`+0.199`** | **`1`** | **`100.0%`** | **`100.0%`** | **`24.65`** | **`1.93×`** |

#### B. Gripper, Contact, Cloth+Pendulum & RP/PP VRAM Scaling
- **MuJoCo 2-Finger Gripper + VBD Soft Block Lift (ADMM RP contacts, 105 frames)**: `stock_i2` has `6.40 mm` RMSE (`260 ms`); `stock_i8` has `0.95 mm` RMSE (`977 ms`); **`draft_i2_d8_sec`** hits **`0.68 mm` RMSE (`290 ms`)** — **9.4× lower error than `stock_i2`**, and **1.40× tighter + 3.37× faster than `stock_i8`**.
- **`example_admm_contact_solver.py` (120 frames, CUDA graph)**: `stock_i2` penetrates `-15.6 mm` (`1.76 ms`); Newton default `stock_i12` penetrates `-0.8 mm` (`8.75 ms`); **`draft_i2_d8_diag`** penetrates only **`-1.4 mm`** (**11.1× tighter than `stock_i2`**) at `0.00001 m` RMSE and **`2.37 ms`** (**3.69× faster than `stock_i12`**).
- **`example_mujoco_vbd_admm_solver.py` (120 frames, CUDA graph)**: **`draft_i3_d8_sec`** achieves **`0.040 m` RMSE (`17.6 ms`)**, **2.26× tighter and 2.05× faster than `stock_i8` (`0.090 m`, `36.1 ms`)**. (Honest limitation: at `i=2`, the 1-DOF revolute pendulum link is anisotropic so scalar diagonal draft adds a small swing-phase shift at `i=2` before `i=3` resolves it, though both `cloth_gap` and `pend_gap` are already tighter than `stock_i2`.)
- **Injection 2 RP+PP Scaling (`N = 2,304` particles)**: Bounded capacity (`contact_max_per_particle=16`) + lazy candidate skip + GPU hash warm-start drops solver VRAM **47.3×** (`280.14 MB → 5.92 MB`) and speeds up CUDA-graph steps **1.35×** (`0.878 → 0.651 ms`).
- **Honest Failure Mode (`draft_i3_d8_sec` on RR friction)**: Running secant updates *twice* per substep (`iters=3, alpha=0.5`) on noisy rigid-rigid Coulomb friction over-damps compliance (`0%` Franka success). Recommendation: default to **diagonal effective-inertia draft (`subspace_secant_alpha=0.0`)** for rigid-rigid frictional manipulation (`100%` on `vbd-cable` w=1/8 and `xpbd-chain` w=1 at **1.94–2.00×** speedup), and enable **`subspace_secant_alpha=0.5` with `iterations=2`** for deformable cloth/soft-body coupling (up to **9.4×** tighter RMSE).
