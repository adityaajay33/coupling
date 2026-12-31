# coupling

Systems-level research and GPU-accelerated prototypes for making multi-solver physics coupling faster inside [NVIDIA Newton](https://github.com/newton-physics/newton), inspired by LLM inference systems (PagedAttention, hash-indexed KV caches, speculative prefill/decode/verify, and concurrent CUDA Graph DAGs).

See [RESEARCH.md](RESEARCH.md) for the full architectural audit, mathematical derivations, failure diagnoses, and [results.tsv](results.tsv) for the complete experiment ledger.

## Headline Results (NVIDIA RTX PRO 4000 Blackwell, CUDA Graphs)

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

- [`coupling/dual_kv_cache.py`](coupling/dual_kv_cache.py) — **Track A**: Lock-free `wp.atomic_cas` GPU hash Dual KV Cache, bounded active capacity, fused dual update (`DualKVCacheADMM`).
- [`coupling/subspace_kv_cache.py`](coupling/subspace_kv_cache.py) — **Track B**: Prefill -> Speculative KV-Compliance Draft -> Exact Verify with proximal-decontaminated BFGS-gated secant learning (`SpeculativeSubspaceADMM`).
- [`coupling/proxy_kv_accel.py`](coupling/proxy_kv_accel.py) — **Track C**: GPU `wp.mat44` sliding-window Anderson/IQN-ILS KV cache & temporal force predictor (`ProxyKVAccelerated`).
- [`coupling/stream_coupled.py`](coupling/stream_coupled.py) — **Track D**: Fork-join multi-stream CUDA Graph DAG solver (`ConcurrentSpeculativeADMM`) & active-contact dual-graph dispatcher (`DualGraphADMMRunner`).
- [`coupling/benchmarks.py`](coupling/benchmarks.py) & [`coupling/profiler.py`](coupling/profiler.py) — 4 Newton multi-physics coupling scenes + CUDA-event phase profiler.
- [`tests/`](tests/) — 17 GPU unit tests covering hash exactness, TTL expiry, secant learning + curvature admission, unstable fixed-point Anderson convergence, multi-stream parity, and CUDA graph capture.
- [`scripts/`](scripts/) — Reproducible baseline & Track A–D experiment scripts.

## Running Tests & Benchmarks

Requires NVIDIA Warp and `newton-physics/newton` on `PYTHONPATH`:

```bash
PYTHONPATH=.:/path/to/newton python -m unittest discover -s tests -v
PYTHONPATH=.:/path/to/newton python scripts/exp_track_a.py
PYTHONPATH=.:/path/to/newton python scripts/exp_track_b.py
PYTHONPATH=.:/path/to/newton python scripts/exp_track_c.py
PYTHONPATH=.:/path/to/newton python scripts/exp_track_d.py
PYTHONPATH=.:/path/to/newton python scripts/exp_final_scaling.py
```
