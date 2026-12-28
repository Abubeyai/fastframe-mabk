# FastFrame-MABK — Social Media Launch Kit

> **Live Site:** https://abubeyai.github.io/fastframe-mabk/  
> **GitHub Repo:** https://github.com/Abubeyai/fastframe-mabk

---

## 1. X.com (Twitter) — Thread (copy each post)

**Post 1/4 (Hook):**
I just ran a novel constant-depth quantum protocol—**FastFrame-MABK**—on IBM's 156-qubit Heron r2 processor (`ibm_fez`) across 145,152 hardware shots.

At 33 physical qubits (N=17), our dynamic circuit using IBM's new `measure_2` instruction beat the unitary baseline by **+21.1%** in estimated fidelity—at **10× shallower CZ depth (2 vs 20)**.

🧵 Here's what we found + live site & code: https://abubeyai.github.io/fastframe-mabk/

**Post 2/4 (The Crossover):**
Constant-depth GHZ crossover on real heavy-hex hardware (`ibm_fez`):
• N=5 (9q): Unitary leads (F = 0.780), M₅ = 11.641 ± 0.121 (63.1σ > LHV, 2.7σ > DI-biseparable 11.314)
• N=13 (25q): **CROSSOVER** — `dyn_fast_pf` overtakes unitary (F_est 0.412 vs 0.400)
• N=17 (33q): **+21.1% gain** (0.291 vs 0.240) & **2.31× stronger ⟨X¹⁷⟩ coherence**

**Post 3/4 (Novel Instruction Ablations):**
We ran controlled ablations of IBM's Nov 2026 calibrated ops:
• `measure_2` (1.34 μs) vs standard `measure` (1.66 μs): **+0.828 M₅** (+4.0σ) at N=5 & **+9–11%** relative F_est at N=13, 17
• `xslow` (1.0 μs echo): Highest dynamic M₅ (9.117 ± 0.145) in Run 1, but costs Z-basis population at large N
• Software Pauli-frame vs sequential FPGA `if_test`: saves **ΔM₅ = +1.000** at N=5

**Post 4/4 (Usable Output + Open Code):**
Using long-range GHZ-projected CHSH across 8 links (Q111 ↔ Q103, 16,384 shots, zero post-selection), we hit **S = 2.1550 ± 0.0263 (5.9σ > 2.0)** and extracted **408 bits (51 bytes)** via a GF(2) Toeplitz extractor (`ε = 2⁻³²`). *(Single-chip caveat: locality loophole remains open; research-grade hardware entropy.)*

Total QPU time: just **77 seconds**!
Code + datasets + OpenQASM 3 CLI: https://github.com/Abubeyai/fastframe-mabk
Interactive site: https://abubeyai.github.io/fastframe-mabk/

#QuantumComputing #Qiskit #IBMQuantum #Physics #OpenSource

---

## 2. Instagram Caption (Pair with `social_card.png`)

Just ran my own research-grade quantum protocol on a real 156-qubit IBM Heron r2 quantum computer (`ibm_fez`) — **145,152 shots** in just **77 seconds** of QPU time! ⚛️

**FastFrame-MABK** combines constant-depth dynamic circuits, IBM's brand-new fast mid-circuit measurement (`measure_2`), Mermin–Klyshko nonlocality testing, and a cryptographic Toeplitz randomness extractor.

Key hardware discoveries:
• **Crossover at 25 qubits (N=13):** Constant-depth dynamic `measure_2` officially overtakes the traditional unitary ladder.
• **33 qubits (N=17):** **10× shallower 2-qubit depth** (2 vs 20), **+21.1% higher estimated fidelity**, and **2.31× stronger ⟨X¹⁷⟩ coherence**.
• **Mermin M₅ = 11.641 ± 0.121:** Beats the classical hidden-variable limit by **63.1σ** and the strict device-independent biseparable bound (11.314) by **2.7σ**.
• **Usable output:** Long-range CHSH (`S = 2.155 ± 0.026`, 5.9σ > 2.0) extracted into **408 bits (51 bytes)** of Bell-witnessed hardware randomness. *(Note: single-chip test, locality loophole remains open.)*

Explore the interactive site & open-source Python/Qiskit toolkit — link in bio! 🔗
`https://abubeyai.github.io/fastframe-mabk/` | `https://github.com/Abubeyai/fastframe-mabk`

#quantumcomputing #ibmquantum #qiskit #quantum #physics #computerscience #deeptech #stem #coding #research #cryptography #opensource

---

## 3. Facebook Post (Pair with `social_card.png`)

I just designed, verified, and ran a real quantum computing experiment — **FastFrame-MABK** — on IBM's 156-qubit Heron r2 quantum processor (`ibm_fez`)!

Instead of running a toy textbook circuit, this project benchmarks constant-depth dynamic quantum circuits using IBM's new November 2026 fast mid-circuit measurement (`measure_2`) and extended echo (`xslow`) instructions, tests multipartite Bell nonlocality, and feeds real quantum hardware measurements into a Toeplitz randomness extractor to produce usable random bytes.

Here are the real results from **145,152 shots** (only **77 seconds** of QPU runtime):
✅ **Dynamic vs. Unitary Crossover:** At **N=13 (25 physical qubits)**, constant-depth `measure_2` circuits overtake the coherent unitary ladder. At **N=17 (33 physical qubits)**, they run at **10× shallower CZ depth (2 vs 20)**, boost estimated fidelity by **+21.1%**, and deliver **2.31× stronger ⟨X¹⁷⟩ coherence**.
✅ **5-Qubit Mermin–Klyshko Nonlocality:** `M₅ = 11.641 ± 0.121` — violating the classical limit (`4.0`) by **63.1σ**, Pauli-biseparable (`8.0`) by **30.0σ**, and the device-independent biseparable bound (`11.314`) by **2.7σ**.
✅ **Fast-MCM & Echo Science:** `measure_2` consistently beats standard `measure`, while `xslow` boosts phase-sensitive `M₅` at small N (9.117 ± 0.145) at a Z-basis relaxation cost on longer chains. Software Pauli-frame tracking saves an extra `ΔM₅ = +1.000` over sequential FPGA feed-forward.
✅ **Bell-Witnessed Randomness Beacon:** Long-range CHSH across 8 heavy-hex links hit `S = 2.1550 ± 0.0263` (**5.9σ > 2.0**), producing **408 bits (51 bytes)** of extracted quantum randomness (`ε = 2⁻³²`). *(Caveat: on a single superconducting chip the locality loophole stays open, so this is research-grade hardware entropy rather than adversarial cryptography.)*

Interactive results website: https://abubeyai.github.io/fastframe-mabk/
Full open-source Qiskit code, CLI & raw datasets: https://github.com/Abubeyai/fastframe-mabk

#QuantumComputing #IBMQuantum #Qiskit #Science #Technology #OpenSource
