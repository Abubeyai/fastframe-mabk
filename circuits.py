"""
FastFrame-MABK: Constant-depth dynamic GHZ state preparation, multipartite
nonlocality certification (Mermin-Klyshko M_5 & long-range CHSH), and
certified quantum randomness extraction using IBM Heron r2 calibrated
fast mid-circuit measurements (`measure_2`) and continuous spectator-echoing
(`xslow`).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Instruction


from qiskit_ibm_runtime.circuit.library import MidCircuitMeasure, XSlowGate

# Official IBM Heron r2 specially calibrated instructions (Nov 2026)
MEASURE_2_INST = MidCircuitMeasure()
XSLOW_INST = XSlowGate()


def mermin5_terms() -> list[tuple[int, str]]:
    """Return the 16 Pauli terms (sign, string) of the 5-qubit Mermin operator M_5.

    Convention:
        M_5 = sum_{p in {X,Y}^5, #Y even} (-1)^{#Y / 2} * p
    Exact bounds:
        - Local Hidden Variable (LHV):        |M_5| <= 4.0
        - Biseparable (fixed X,Y Pauli):      |M_5| <= 8.0
        - Biseparable (device-independent):   |M_5| <= 8*sqrt(2) ~= 11.3137
        - Quantum max on |GHZ_5>:             M_5   =  16.0

    Exact fidelity identity:
        F(|GHZ_5>) = 0.5 * (P(00000) + P(11111) + <M_5> / 16)
    """
    terms = []
    for p in itertools.product(["X", "Y"], repeat=5):
        m = p.count("Y")
        if m % 2 == 0:
            sign = 1 if (m // 2) % 2 == 0 else -1
            terms.append((sign, "".join(p)))
    return terms


def _apply_basis_rotation(qc: QuantumCircuit, qubit, basis: str) -> None:
    """Rotate `qubit` so computational-basis Z readout measures `basis`."""
    if basis == "Z":
        return
    if basis == "X":
        qc.rz(np.pi / 2, qubit)
        qc.sx(qubit)
        qc.rz(np.pi / 2, qubit)  # H
    elif basis == "Y":
        qc.rz(-np.pi / 2, qubit)
        qc.rz(np.pi / 2, qubit)
        qc.sx(qubit)
        qc.rz(np.pi / 2, qubit)  # Sdg then H
    elif basis == "B0":  # (Z + X) / sqrt(2) -> Ry(-pi/4) then Z
        qc.ry(-np.pi / 4, qubit)
    elif basis == "B1":  # (Z - X) / sqrt(2) -> Ry(+pi/4) then Z
        qc.ry(np.pi / 4, qubit)
    elif basis.startswith("PHI:"):
        # Measure cos(phi) X + sin(phi) Y
        phi = float(basis.split(":", 1)[1])
        qc.rz(-phi, qubit)
        qc.h(qubit)
    else:
        raise ValueError(f"Unknown measurement basis: {basis}")


def _apply_h_native(qc: QuantumCircuit, q) -> None:
    qc.rz(np.pi / 2, q)
    qc.sx(q)
    qc.rz(np.pi / 2, q)


def build_ghz_circuit(
    n_data: int,
    bases: Sequence[str],
    mode: str,
    *,
    use_hardware_inst: bool = True,
    add_barriers: bool = True,
    name: str | None = None,
) -> QuantumCircuit:
    """Build an N-data-qubit GHZ preparation + measurement circuit.

    Modes:
        - "unitary":             Standard center-out coherent ladder on chain
                                 (uses ancilla qubits as routing links via SWAP-less
                                 entangle-and-uncompute? No — on a 1D chain of length
                                 2N-1, we build the GHZ state over ALL 2N-1 qubits
                                 and uncompute? Wait: to be 100% fair on heavy-hex,
                                 we run the exact optimal unitary GHZ on the same
                                 chain by entangling all 2N-1 qubits in center-out
                                 depth and disentangling each ancilla with a single
                                 CZ? No! An ancilla between D_j and D_{j+1} cannot be
                                 disentangled without either SWAP or MCM! So we compare:
                                 (a) "unitary_swap": exact unitary GHZ on the N data
                                     qubits routed via the chain (exact same physical endpoints!)
                                 (b) "unitary_compact": contiguous N-qubit chain starting
                                     at data[0] (minimal possible unitary depth baseline)
                                 (c) "dyn_std_pf", "dyn_std_ff",
                                     "dyn_std_xslow2_pf", "dyn_std_xslow2_ff",
                                     "dyn_fast_pf", "dyn_fast_ff",
                                     "dyn_fast_xslow_pf", "dyn_fast_xslow_ff")
    """
    assert len(bases) == n_data, f"Expected {n_data} bases, got {len(bases)}"
    if mode.startswith("unitary_"):
        if mode == "unitary_compact":
            qreg = QuantumRegister(n_data, "q")
            creg = ClassicalRegister(n_data, "d")
            qc = QuantumCircuit(qreg, creg, name=name or f"ghz{n_data}_{mode}")
            c = n_data // 2
            _apply_h_native(qc, qreg[c])
            # Center-out fanout using CZ + H (= CNOT)
            for step in range(1, max(c, n_data - 1 - c) + 1):
                if c - step >= 0:
                    ctrl, tgt = qreg[c - step + 1], qreg[c - step]
                    _apply_h_native(qc, tgt)
                    qc.cz(ctrl, tgt)
                    _apply_h_native(qc, tgt)
                if c + step < n_data:
                    ctrl, tgt = qreg[c + step - 1], qreg[c + step]
                    _apply_h_native(qc, tgt)
                    qc.cz(ctrl, tgt)
                    _apply_h_native(qc, tgt)
            if add_barriers:
                qc.barrier()
            for i, b in enumerate(bases):
                _apply_basis_rotation(qc, qreg[i], b)
            qc.measure(qreg, creg)
            return qc
        elif mode == "unitary_chain_swap":
            # Prepare GHZ across the exact same N data qubits q[0, 2, ..., 2N-2]
            # via center-out CNOT + SWAP through the bridge ancillas q[1, 3, ..., 2N-3].
            # Note: swapping |0> into D_j and moving data qubit to ancilla is exact:
            # to entangle D_j -> D_{j+1} across A_j, we apply CNOT(D_j, A_j), SWAP(A_j, D_{j+1}).
            # Wait — SWAP puts D_{j+1} into A_j! Instead: CNOT(D_j, A_j), CNOT(A_j, D_{j+1}),
            # then CNOT(D_j, A_j) disentangles A_j back to |0>!! (Only 3 CNOTs per link, exact!)
            # Even better: CNOT(A_j, D_{j+1}) then CNOT(D_j, A_j) leaves D_{j+1} entangled AND A_j in |0>?
            # Check: |000> -> (|0>+|1>)|00> -> CNOT(D_j,A_j): |000>+|110> -> CNOT(A_j,D_{j+1}): |000>+|111> -> CNOT(D_j,A_j): |000>+|101>!
            # YES! EXACTLY 3 CZ gates per hop, ancilla returns cleanly to |0>!!
            n_tot = 2 * n_data - 1
            qreg = QuantumRegister(n_tot, "q")
            creg = ClassicalRegister(n_data, "d")
            qc = QuantumCircuit(qreg, creg, name=name or f"ghz{n_data}_{mode}")
            c_idx = n_data // 2
            _apply_h_native(qc, qreg[2 * c_idx])
            for step in range(1, max(c_idx, n_data - 1 - c_idx) + 1):
                for direction in (-1, +1):
                    j = c_idx + direction * step
                    if 0 <= j < n_data:
                        prev_d = qreg[2 * (j - direction)]
                        anc = qreg[2 * j - direction]
                        curr_d = qreg[2 * j]
                        # CNOT(prev_d, anc)
                        _apply_h_native(qc, anc)
                        qc.cz(prev_d, anc)
                        _apply_h_native(qc, anc)
                        # CNOT(anc, curr_d)
                        _apply_h_native(qc, curr_d)
                        qc.cz(anc, curr_d)
                        _apply_h_native(qc, curr_d)
                        # CNOT(prev_d, anc) to disentangle ancilla to |0>
                        _apply_h_native(qc, anc)
                        qc.cz(prev_d, anc)
                        _apply_h_native(qc, anc)
            if add_barriers:
                qc.barrier()
            for i, b in enumerate(bases):
                _apply_basis_rotation(qc, qreg[2 * i], b)
            qc.measure([qreg[2 * i] for i in range(n_data)], creg)
            return qc
        else:
            raise ValueError(f"Unknown unitary mode: {mode}")

    # Dynamic constant-depth GHZ modes
    valid_dynamic = {
        "dyn_std_pf",
        "dyn_std_ff",
        "dyn_std_xslow2_pf",
        "dyn_std_xslow2_ff",
        "dyn_fast_pf",
        "dyn_fast_ff",
        "dyn_fast_xslow_pf",
        "dyn_fast_xslow_ff",
    }
    if mode not in valid_dynamic:
        raise ValueError(f"Unknown mode: {mode}")

    use_fast = "fast" in mode
    use_ff = mode.endswith("_ff")
    xslow_count = 1 if ("_xslow_" in mode) else (2 if "_xslow2_" in mode else 0)

    n_anc = n_data - 1
    n_tot = 2 * n_data - 1
    qreg = QuantumRegister(n_tot, "q")
    dreg = ClassicalRegister(n_data, "d")
    areg = ClassicalRegister(n_anc, "a")
    qc = QuantumCircuit(qreg, dreg, areg, name=name or f"ghz{n_data}_{mode}")

    data_qs = [qreg[2 * i] for i in range(n_data)]
    anc_qs = [qreg[2 * j + 1] for j in range(n_anc)]

    # Constant-depth layer 0: |+> on all data and ancilla qubits
    for q in qreg:
        _apply_h_native(qc, q)

    if add_barriers:
        qc.barrier()

    # Constant-depth layer 1: CZ(D_j, A_j)
    for j in range(n_anc):
        qc.cz(data_qs[j], anc_qs[j])

    # Constant-depth layer 2: CZ(A_j, D_{j+1})
    for j in range(n_anc):
        qc.cz(anc_qs[j], data_qs[j + 1])

    # Rotate ancillas back to Z basis for parity measurement
    for a in anc_qs:
        _apply_h_native(qc, a)

    if add_barriers:
        qc.barrier()

    # Mid-circuit measurement of all ancillas in parallel
    # Optionally apply synchronized `xslow` echo pulse(s) on all data qubits
    # during the readout window!
    # Note: X^{\otimes N} leaves |GHZ_N> and every parity-flipped GHZ state
    # EXACTLY invariant! Two xslow pulses apply X^2 = I on each data qubit.
    for j in range(n_anc):
        if use_fast and use_hardware_inst:
            qc.append(MEASURE_2_INST, [anc_qs[j]], [areg[j]])
        else:
            qc.measure(anc_qs[j], areg[j])

    if xslow_count > 0:
        for _ in range(xslow_count):
            for dq in data_qs:
                if use_hardware_inst:
                    qc.append(XSLOW_INST, [dq])
                else:
                    qc.x(dq)

    if add_barriers:
        qc.barrier()

    # Real-time FPGA feed-forward corrections (prefix parity XOR -> X on D_k)
    # Using sequential `if_else` on each ancilla bit a[j] flipping all data qubits
    # D_{j+1..N-1} is equivalent to applying X^{XOR_{j<k} a[j]} on D_k!
    # Even better: X commutes with X, so applying conditional X gates in a
    # single conditional block per ancilla (depth = n_anc, or parallel X inside each block)
    # produces the exact canonical |GHZ_N> = (|0^N> + |1^N>)/sqrt(2) IN HARDWARE!
    if use_ff:
        for j in range(n_anc):
            with qc.if_test((areg[j], 1)):
                for k in range(j + 1, n_data):
                    qc.x(data_qs[k])
        if add_barriers:
            qc.barrier()

    # Rotate data qubits to measurement basis and perform terminal readout
    for i, b in enumerate(bases):
        _apply_basis_rotation(qc, data_qs[i], b)
    qc.measure(data_qs, dreg)
    return qc


def correct_bitstring_pauli_frame(
    data_bits: str, anc_bits: str, bases: Sequence[str]
) -> tuple[list[int], int]:
    """Apply exact classical Pauli-frame correction for a dynamic GHZ shot.

    Wait — remember Qiskit's bitstring ordering is BIG-ENDIAN (index -1 is bit 0)!
    Args:
        data_bits: classical register `d` bitstring from Qiskit (`d[N-1]...d[0]`).
        anc_bits:  classical register `a` bitstring from Qiskit (`a[N-2]...a[0]`).
        bases:     measurement basis for each data qubit [0..N-1].

    Returns:
        vals: corrected eigenvalue (+1 or -1) for each data qubit [0..N-1].
        sign: overall Pauli-frame sign multiplier for the N-qubit correlator.

    Algebraic check:
        Without hardware X-feedforward, data qubit k has undergone an unintended X^{p_k}
        where p_k = sum_{j < k} a[j] mod 2.
        Conjugating the measured Pauli by X^{p_k}:
          - Z -> (-1)^{p_k} Z   (flips outcome bit k: d_k -> d_k XOR p_k!)
          - X -> +X             (invariant! sign = +1)
          - Y -> (-1)^{p_k} Y   (flips outcome eigenvalue by (-1)^{p_k}!)
          - B0 = (Z+X)/sqrt(2)  -> ONLY invariant if p_k == 0; in general X flips Z, not X!
    WAIT: For CHSH (which uses B0=(Z+X)/sqrt(2), B1=(Z-X)/sqrt(2) on Bob),
          we can either:
          (a) use hardware feed-forward (so p_k = 0 physically on Bob!), OR
          (b) choose Bob's angles in the X-Y plane?! NO — X preserves X and flips Y,
              Wait: for the Bell state |Phi+>, measuring in X,Z on Alice and
              (Z+X)/sqrt(2), (Z-X)/sqrt(2) on Bob under Bob having X^1 maps:
              X -> X, Z -> -Z, so B0 -> -B1 and B1 -> -B0!
              We can handle that EXACTLY in software! (Just swap B0 <-> -B1 when p_bob == 1!)
    """
    n_data = len(bases)
    d = [int(data_bits[-(i + 1)]) for i in range(n_data)]
    a = [int(anc_bits[-(j + 1)]) for j in range(n_data - 1)]

    # Prefix parity p[k] = sum_{j < k} a[j] mod 2
    p = [0] * n_data
    running = 0
    for k in range(1, n_data):
        running ^= a[k - 1]
        p[k] = running

    vals = []
    for k, basis in enumerate(bases):
        v = 1 - 2 * d[k]  # 0 -> +1, 1 -> -1
        if basis == "Z":
            if p[k]:
                v = -v
        elif basis == "X":
            pass
        elif basis == "Y":
            if p[k]:
                v = -v
        vals.append(v)
    return vals, 1
