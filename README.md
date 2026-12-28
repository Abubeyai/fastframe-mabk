# FastFrame-MABK

**Constant-Depth Dynamic Multipartite Nonlocality, Fast-MCM Scaling Crossover, and Bell-Certified Quantum Randomness on IBM Heron r2 (156 Qubits).**

🌐 **Live Interactive Site:** https://abubeyai.github.io/fastframe-mabk/

![FastFrame-MABK IBM Heron r2 Results](docs/social_card_landscape.png)

## Overview

FastFrame-MABK is a self-contained, research-grade Qiskit 2.x toolkit combining:
1. **Noise-optimal heavy-hex chain selection** weighted by live CZ, `measure_2`, `measure`, and `sx` calibration data.
2. **Constant-depth dynamic GHZ state preparation** (`cz_depth = 2` for *any* `N`, vs `O(N)` for unitary ladders) using IBM Heron r2's November 2026 specially calibrated instructions:
   - `MidCircuitMeasure` (`measure_2`, 1,340 ns vs 1,660 ns standard `measure` on `ibm_fez`; 1,380 ns vs 2,180 ns on `ibm_kingston`).
   - `XSlowGate` (`xslow`, 1,000 ns extended bit-flip gate for spectator echo ablation).
   - Real-time FPGA `if_test` feed-forward vs zero-latency software Pauli-frame tracking.
3. **Exact 5-qubit Mermin–Klyshko (`M_5`) & Direct GHZ Fidelity Estimation** from the same 17 circuits (`F_GHZ5 = 0.5 * (P(0^5) + P(1^5) + <M_5>/16)`).
4. **Long-range GHZ-projected CHSH** across 8 heavy-hex links with **zero post-selection** (100% shot retention via exact `Z^q X^p` frame correction).
5. **Pironio/Acín min-entropy bounding + FFT-accelerated GF(2) Toeplitz strong randomness extractor** producing usable, Bell-certified random bytes (`eps_ext = 2^-32`).

## Key Hardware Results (`ibm_fez`, 156-qubit Heron r2, 77 s total QPU time)

- **Dynamic vs Unitary Crossover:**
  - `N = 5` (9 q): `unitary_chain_swap` achieves **`M_5 = 11.641 ± 0.121`** (`F_GHZ5 = 0.7798 ± 0.0091`), beating LHV (`4.0`) by **63.1σ**, Pauli-biseparable (`8.0`) by **30.0σ**, and strict device-independent biseparable (`8√2 = 11.314`) by **2.7σ**.
  - `N = 13` (25 q): **`dyn_fast_pf` overtakes unitary** (`F_est = 0.4121` vs `0.4004`; `P = 0.5820` vs `0.5430`; `cz_depth = 2` vs `16`).
  - `N = 17` (33 q): **`dyn_fast_pf` outperforms unitary by +21.1% in `F_est`** (`0.2910` vs `0.2402`) and **2.31× in `<X^17>` coherence** (`+0.1621 ± 0.0308` vs `+0.0703 ± 0.0312`) at **10× shallower CZ depth** (`2` vs `20`).
- **Fast-MCM (`measure_2`) vs Standard `measure`:** Consistent win across every size (`+9.4%` to `+11.3%` relative `F_est` gain at `N = 13, 17`; `+0.83` `M_5` gain at `N = 5`).
- **`xslow` Echo Trade-off:** Boosts phase-sensitive `M_5` on `N = 5` in Run 1 (`9.035 → 9.117`), while incurring Z-basis population relaxation cost on longer chains (`N = 13, 17`).
- **Long-Range CHSH & Certified Randomness:** `S = 2.1550 ± 0.0263` (**5.9σ > 2.0**, `S_3σ = 2.0761`), yielding **408 certified extracted bits (51 bytes)** at `eps_ext = 2^-32`.

## Quick Start

```bash
# Inspect certified randomness beacon metadata
python3 fastframe_mabk/cli.py beacon --format info

# Draw a 32-byte certified quantum random hex key
python3 fastframe_mabk/cli.py beacon --bytes 32 --format hex

# Export any constant-depth FastFrame-MABK circuit to OpenQASM 3
python3 fastframe_mabk/cli.py qasm --n-data 9 --mode dyn_fast_pf --bases XXXXXXXXX
```

## Files

- `circuits.py`: Unitary & constant-depth dynamic GHZ builders (`measure_2`, `xslow`, `if_test`, exact Pauli-frame decoder)
- `extractor.py`: Pironio min-entropy bound, Hoeffding LCB, FFT Toeplitz extractor, statistical diagnostics
- `run_experiment_v2.py`: Homogeneous-schema `ibm_fez` multi-suite runner (`N = 5, 9, 13`)
- `run_fez_peak.py`: CZ-optimal parallel runner (`N = 5, 17` + 16,384-shot CHSH harvest)
- `run_kingston_peak.py`: Ready-to-run script for `ibm_kingston` when queue is clear
- `cli.py`: CLI for beacon extraction, OpenQASM 3 export, and summaries
- `results/`: Full JSON experimental datasets and certified random beacon
