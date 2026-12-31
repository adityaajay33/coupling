# coupling

Systems-level research and GPU-accelerated prototypes for making multi-solver physics coupling faster inside [NVIDIA Newton](https://github.com/newton-physics/newton), inspired by LLM inference systems (PagedAttention, hash-indexed KV caches, speculative prefill/decode/verify, and concurrent CUDA Graph DAGs).

See [RESEARCH.md](RESEARCH.md) for the full architectural audit, mathematical derivations, failure diagnoses, and [results.tsv](results.tsv) for the complete experiment ledger.

## Upstream Newton Minimal Patch (`patches/newton_admm_kv_speculative.patch`)

Both highest-leverage wins were injected directly into Newton's `SolverCoupledADMM` (`admm_utils.py` + `solver_coupled_admm.py`, clean `git apply` on `newton-physics/newton` `b5d96db`, **29/29 upstream `test_admm_coupled_solver.py` + 7/7 new TDD patch tests passing**):

- **Injection 1 (`subspace_draft_iterations`, `subspace_secant_alpha`)**: Speculative subspace draft between exact ADMM passes using live proximal-lumped articulated effective inertia (`body_effective_mass`) and optional zero-warmup CUDA-graph-safe secant compliance.
- **Injection 2 (`contact_max_per_particle`, default `16`)**: Bounded RP/PP contact capacity, lazy $O(N \times M)$ candidate skipping, and lock-free `wp.atomic_cas` GPU hash dual warm-start (preserves `world_mask` partial resets).

| Real Newton Multiphysics Task (RTX PRO 4000 Blackwell) | Equal-Budget Stock (`i=2`) | Newton Default | Patched (`i=2, draft=8`) | Outcome |
|---|---:|---:|---:|---|
| Franka FR3 `vbd-cable` (`world_count=8`, 405 frames) | `0.0%` (`132 mm`, drops all 8) | `100.0%` (`0 mm`, `47.6 ms`, `i=5`) | **`100.0%` (`0 mm`, `24.5 ms`)** | **0% → 100% success**, **1.94× faster** than default |
| Franka FR3 `xpbd-chain` (`world_count=8`, 405 frames) | `0.0%` (`123 mm`, drops all 8) | `100.0%` (`7 mm`, `47.0 ms`, `i=5`) | **`100.0%` (`18 mm`, `23.9 ms`, sec)** | **0% → 100% success**, **1.96× faster** than default |
| Franka FR3 `vbd-cable` (`world_count=1`, 405 frames) | `0.0%` (`131 mm`, dropped) | `100.0%` (`0 mm`, `45.1 ms`, `i=5`) | **`100.0%` (`0 mm`, `22.5 ms`)** | **0% → 100% success**, **2.00× faster** than default |
| Franka FR3 `xpbd-chain` (`world_count=1`, 405 frames) | `0.0%` (`128 mm`, dropped) | `100.0%` (`1 mm`, `42.6 ms`, `i=5`) | **`100.0%` (`3 mm`, `21.7 ms`)** | **0% → 100% success**, **1.96× faster** than default |
| MuJoCo 2-Finger Gripper + VBD Soft Block Lift (ADMM RP) | `6.40 mm` RMSE (`260 ms`) | `0.95 mm` RMSE (`977 ms`, `i=8`) | **`0.68 mm` RMSE (`290 ms`, sec)** | **9.4× lower RMSE** than `i=2`, **3.37× faster** than `i=8` |
| `example_admm_contact_solver` (XPBD pad → ball tray) | `-15.6 mm` pen (`1.76 ms`) | `-0.8 mm` pen (`8.75 ms`, `i=12`) | **`-1.4 mm` pen (`2.37 ms`)** | **11.1× less penetration**, **3.69× faster** than default |
| `example_mujoco_vbd_admm_solver` (cloth + pendulum) | `0.216 m` RMSE (`9.44 ms`) | `0.090 m` RMSE (`36.1 ms`, `i=8`) | **`0.040 m` RMSE (`17.6 ms`, `i=3`)** | **2.26× tighter** and **2.05× faster** than `i=8` |
| RP+PP Scaling (`N=2,304` particles, Injection 2) | `280.1 MB` (`0.878 ms`, cart.) | — | **`5.92 MB` (`0.651 ms`)** | **47.3× less VRAM**, **1.35× faster** |

## Headline Research Prototype Results (NVIDIA RTX PRO 4000 Blackwell, CUDA Graphs)

| Benchmark | Stock Newton | Ours (`A+B+D`) | Speedup | VRAM Saved | Fidelity vs. High-Iter Ref |
|---|---:|---:|---:|---:|---|
| `dense_admm_n96` (`9,216` particles, 12-iter ADMM) | `25.27 ms` (`3.73 GB`) | **`2.10 ms` (`30.5 MB`)** | **12.05×** | **122.2×** | `34.6×` faster contact fill, FP32-exact KV hash |
| `dense_admm_n64` (`4,096` particles, 12-iter ADMM) | `11.58 ms` (`739 MB`) | **`1.81 ms` (`11.0 MB`)** | **6.41×** | **67.2×** | `11.1×` faster contact fill, `0.000048` RMSE |
| `approach_drop_n28` (mixed free-flight + impact) | `4.58 ms` | **`0.48 ms`** | **9.62×** | **30×** | Dual-graph conditional skip (`2.11×` over static graph) |
| `admm_cloth_d28` (stiff VBD cloth + rigid attach) | `2.07 ms` (`22.5 mm` err) | **`0.89 ms` (`4.6 mm` err)** | **2.33×** | — | **5.5× lower RMSE**, **4.9× tighter attachment** |
| `proxy_cloth_bed` (stiff 4:1 mass ratio, 3 iters) | `0.000238` RMSE (Aitken) | **`0.000067` RMSE** | `1.0×` | — | **3.55× higher accuracy** via within-step GPU Anderson |

### What Failed (and Why)
- **Multi-step TTL Dual KV Cache (`ttl > 1`)**: No convergence gain on chattering contacts because unilateral multipliers drop to $\approx 0$ before liftoff by complementarity.
- **Cross-step Proxy Anderson KV (`persist=True`) & Temporal Force Extrapolation**: Degraded accuracy (`2.5×–5×` worse RMSE) because discrete contact activation changes support across timesteps and amplifies collision impulse jitter — explaining why **caching smooth compliance operators** (Track B) works where **caching raw force trajectories** (Track C) fails.

## Repository Layout

- [`patches/newton_admm_kv_speculative.patch`](patches/newton_admm_kv_speculative.patch) — Clean, PR-ready minimal diff implementing Injection 1 + Injection 2 directly on Newton's `SolverCoupledADMM` (`admm_utils.py`, `solver_coupled_admm.py`).
- [`coupling/dual_kv_cache.py`](coupling/dual_kv_cache.py) — **Track A**: Lock-free `wp.atomic_cas` GPU hash Dual KV Cache, bounded active capacity, fused dual update (`DualKVCacheADMM`).
- [`coupling/subspace_kv_cache.py`](coupling/subspace_kv_cache.py) — **Track B**: Prefill -> Speculative KV-Compliance Draft -> Exact Verify with proximal-decontaminated BFGS-gated secant learning (`SpeculativeSubspaceADMM`).
- [`coupling/proxy_kv_accel.py`](coupling/proxy_kv_accel.py) — **Track C**: GPU `wp.mat44` sliding-window Anderson/IQN-ILS KV cache & temporal force predictor (`ProxyKVAccelerated`).
- [`coupling/stream_coupled.py`](coupling/stream_coupled.py) — **Track D**: Fork-join multi-stream CUDA Graph DAG solver (`ConcurrentSpeculativeADMM`) & active-contact dual-graph dispatcher (`DualGraphADMMRunner`).
- [`coupling/benchmarks.py`](coupling/benchmarks.py) & [`coupling/profiler.py`](coupling/profiler.py) — 4 Newton multi-physics coupling scenes + CUDA-event phase profiler.
- [`tests/`](tests/) — 24 GPU unit tests (17 prototype tests + 7 upstream Newton patch TDD tests).
- [`scripts/`](scripts/) — Reproducible baseline, Track A–D, and real Newton multiphysics benchmark scripts (`exp_newton_patch_benchmark.py`).

## Running Tests & Benchmarks

Requires NVIDIA Warp and `newton-physics/newton` on `PYTHONPATH`:

```bash
# Apply clean minimal PR patch to Newton (tested on b5d96db)
git -C /path/to/newton apply /path/to/coupling/patches/newton_admm_kv_speculative.patch

# Verify Newton upstream ADMM suite + patch TDD suite
PYTHONPATH=.:/path/to/newton python -m unittest newton.tests.test_admm_coupled_solver -v
PYTHONPATH=.:/path/to/newton python -m unittest tests.test_newton_patch -v

# Run real Franka / gripper / contact multiphysics benchmarks
PYTHONPATH=.:/path/to/newton python scripts/exp_newton_patch_benchmark.py --suite all --world-count 1
```
