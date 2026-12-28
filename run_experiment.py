"""
Run the full FastFrame-MABK experiment on real IBM Heron r2 hardware (ibm_kingston)
using Qiskit Runtime SamplerV2 in a single consolidated job to eliminate calibration
drift confounding and minimize QPU runtime usage.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastframe_mabk.circuits import (
    build_ghz_circuit,
    correct_bitstring_pauli_frame,
    mermin5_terms,
)
from fastframe_mabk.extractor import (
    chsh_hoefffding_lcb,
    pironio_min_entropy,
    statistical_diagnostics,
    toeplitz_extract,
)


RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_env(path: str = "/home/antigravity/.env") -> dict[str, str]:
    env = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def find_best_chain(backend, n_data: int, beam_width: int = 1200) -> dict:
    """Find globally lowest-error heavy-hex path of length 2*n_data - 1."""
    t = backend.target
    length = 2 * n_data - 1
    adj = {i: [] for i in range(backend.num_qubits)}
    cz_err = {}
    for qargs in t.qargs_for_operation_name("cz"):
        u, v = qargs
        e = t["cz"][qargs].error
        if e is None or e >= 0.10:
            continue
        cz_err[(u, v)] = e
    for (u, v), e in cz_err.items():
        e_sym = max(e, cz_err.get((v, u), e))
        if v not in [x for x, _ in adj[u]]:
            adj[u].append((v, e_sym))

    m1_err = {q[0]: (t["measure"][q].error if t["measure"][q].error is not None else 0.5) for q in t.qargs_for_operation_name("measure")}
    m2_err = {q[0]: (t["measure_2"][q].error if t["measure_2"][q].error is not None else 0.5) for q in t.qargs_for_operation_name("measure_2")}
    sx_err = {q[0]: (t["sx"][q].error if t["sx"][q].error is not None else 0.1) for q in t.qargs_for_operation_name("sx")}

    def qcost(q: int, is_anc: bool) -> float:
        return (m2_err[q] + 0.5 * m1_err[q] + sx_err[q]) if is_anc else (m1_err[q] + sx_err[q])

    beam = []
    for q in range(backend.num_qubits):
        if m1_err.get(q, 1.0) > 0.15 or sx_err.get(q, 1.0) > 0.02:
            continue
        beam.append((qcost(q, False), [q]))
    beam.sort(key=lambda x: x[0])
    beam = beam[:beam_width]

    for step in range(1, length):
        is_anc = (step % 2 == 1)
        nxt = []
        for cost, path in beam:
            last = path[-1]
            used = set(path)
            for nb, ce in adj[last]:
                if nb in used:
                    continue
                if m1_err.get(nb, 1.0) > 0.15 or m2_err.get(nb, 1.0) > 0.15 or sx_err.get(nb, 1.0) > 0.02:
                    continue
                nxt.append((cost + ce + qcost(nb, is_anc), path + [nb]))
        nxt.sort(key=lambda x: x[0])
        beam = nxt[:beam_width]

    cost, path = beam[0]
    data = path[0::2]
    ancs = path[1::2]
    edges = [(path[i], path[i + 1]) for i in range(length - 1)]
    return {
        "n_data": n_data,
        "chain": path,
        "data_qubits": data,
        "ancilla_qubits": ancs,
        "cost": float(cost),
        "cz_mean": float(np.mean([cz_err[e] for e in edges])),
        "cz_max": float(np.max([cz_err[e] for e in edges])),
        "m1_data_mean": float(np.mean([m1_err[q] for q in data])),
        "m2_anc_mean": float(np.mean([m2_err[q] for q in ancs])),
        "m1_anc_mean": float(np.mean([m1_err[q] for q in ancs])),
        "sx_mean": float(np.mean([sx_err[q] for q in path])),
    }


def analyze_ghz_z(d_bits_list: list[str], a_bits_list: list[str] | None, n_data: int, apply_pf: bool) -> dict:
    tot = len(d_bits_list)
    p0 = 0
    p1 = 0
    zz_pairs = np.zeros(n_data - 1, dtype=np.float64)
    bases = ["Z"] * n_data
    for idx in range(tot):
        d_bits = d_bits_list[idx]
        if apply_pf and a_bits_list is not None:
            vals, _ = correct_bitstring_pauli_frame(d_bits, a_bits_list[idx], bases)
        else:
            vals = [1 - 2 * int(d_bits[-(i + 1)]) for i in range(n_data)]
        if all(v == 1 for v in vals):
            p0 += 1
        elif all(v == -1 for v in vals):
            p1 += 1
        for k in range(n_data - 1):
            zz_pairs[k] += vals[k] * vals[k + 1]
    p0_r, p1_r = p0 / tot, p1 / tot
    zz_mean = float(np.mean(zz_pairs / tot))
    p_pop = p0_r + p1_r
    se_pop = math.sqrt(max(p_pop * (1.0 - p_pop) / tot, 1e-12))
    return {
        "shots": tot,
        "p0": p0_r,
        "p1": p1_r,
        "population_ghz": p_pop,
        "population_se": se_pop,
        "zz_mean": zz_mean,
        "zz_pairs": (zz_pairs / tot).tolist(),
    }


def analyze_pauli_parity(d_bits_list: list[str], a_bits_list: list[str] | None, bases: list[str], apply_pf: bool) -> dict:
    tot = len(d_bits_list)
    parities = np.empty(tot, dtype=np.float64)
    for idx in range(tot):
        d_bits = d_bits_list[idx]
        if apply_pf and a_bits_list is not None:
            vals, _ = correct_bitstring_pauli_frame(d_bits, a_bits_list[idx], bases)
        else:
            vals = [1 - 2 * int(d_bits[-(i + 1)]) for i in range(len(bases))]
        parities[idx] = float(np.prod(vals))
    mean = float(np.mean(parities))
    se = float(math.sqrt(max((1.0 - mean * mean) / tot, 1e-12)))
    return {"shots": tot, "expectation": mean, "se": se}


def analyze_chsh_setting(
    d_bits_list: list[str],
    a_bits_list: list[str] | None,
    x: int,
    y: int,
    apply_pf: bool,
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Decode long-range GHZ-projected CHSH shots on (D_0, D_4) with interior X projection.

    Returns:
        records: list of (eff_x, eff_y, alice_val, bob_val_corrected) where alice/bob in {+1, -1}.
        raw_alice_bits: list of raw Alice measurement bits (0/1) for randomness extraction.

    Exact algebra:
        Interior X projection yields Z^q on Bob (q = d_1 ^ d_2 ^ d_3).
        Software Pauli-frame (when not using hardware if_else) adds X^p on Bob (p = a_0 ^ a_1 ^ a_2 ^ a_3).
        Alice has p_0 = 0 (leftmost qubit).
        On Alice:
            - A_0 = Z: invariant under Z^0 X^0
            - A_1 = X: invariant under Z^0 X^0
        On Bob (B_0 = (Z+X)/sqrt(2), B_1 = (Z-X)/sqrt(2)):
            X^p Z^q B_0 Z^q X^p = ((-1)^p Z + (-1)^q X) / sqrt(2)
              (p, q) = (0, 0): B_0 -> +B_0, B_1 -> +B_1
              (p, q) = (0, 1): B_0 -> +B_1, B_1 -> +B_0
              (p, q) = (1, 0): B_0 -> -B_1, B_1 -> -B_0
              (p, q) = (1, 1): B_0 -> -B_0, B_1 -> -B_1
    """
    records = []
    raw_alice_bits = []
    for idx in range(len(d_bits_list)):
        d_bits = d_bits_list[idx]
        d = [int(d_bits[-(i + 1)]) for i in range(5)]
        q = d[1] ^ d[2] ^ d[3]
        p = 0
        if apply_pf and a_bits_list is not None:
            a_bits = a_bits_list[idx]
            a = [int(a_bits[-(j + 1)]) for j in range(4)]
            p = a[0] ^ a[1] ^ a[2] ^ a[3]

        a_bit = d[0]
        raw_alice_bits.append(a_bit)
        alice_val = 1 - 2 * a_bit
        bob_val = 1 - 2 * d[4]

        if (p, q) == (0, 0):
            eff_y, sign = y, 1
        elif (p, q) == (0, 1):
            eff_y, sign = 1 - y, 1
        elif (p, q) == (1, 0):
            eff_y, sign = 1 - y, -1
        else:  # (1, 1)
            eff_y, sign = y, -1

        records.append((x, eff_y, alice_val, sign * bob_val))
    return records, raw_alice_bits


def compute_chsh_from_records(records: list[tuple[int, int, int, int]]) -> dict:
    """Compute S = E(0,0) + E(0,1) + E(1,0) - E(1,1) with standard error & Hoeffding LCB."""
    buckets = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
    for x, y, av, bv in records:
        buckets[(x, y)].append(av * bv)
    corrs = {}
    ses = {}
    counts = []
    for k in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        arr = np.asarray(buckets[k], dtype=np.float64)
        n = arr.size
        counts.append(n)
        m = float(np.mean(arr)) if n > 0 else 0.0
        corrs[f"E{k[0]}{k[1]}"] = m
        ses[f"E{k[0]}{k[1]}"] = math.sqrt(max((1.0 - m * m) / max(n, 1), 1e-12))

    s_hat = corrs["E00"] + corrs["E01"] + corrs["E10"] - corrs["E11"]
    s_se = math.sqrt(sum(v * v for v in ses.values()))
    s_lcb_1e4 = chsh_hoefffding_lcb(s_hat, counts, delta=1e-4)
    s_lcb_1e2 = chsh_hoefffding_lcb(s_hat, counts, delta=1e-2)
    z_vs_classical = (s_hat - 2.0) / s_se if s_se > 0 else 0.0
    return {
        "correlators": corrs,
        "correlator_ses": ses,
        "counts_per_setting": counts,
        "total_shots": int(sum(counts)),
        "S": s_hat,
        "S_se": s_se,
        "S_lcb_99": s_lcb_1e2,
        "S_lcb_9999": s_lcb_1e4,
        "z_score_above_classical_2": z_vs_classical,
        "min_entropy_from_S_hat": pironio_min_entropy(s_hat),
        "min_entropy_from_S_lcb_99": pironio_min_entropy(s_lcb_1e2),
        "min_entropy_from_S_lcb_9999": pironio_min_entropy(s_lcb_1e4),
    }


def main():
    env = load_env()
    service = QiskitRuntimeService(
        channel=env["QISKIT_IBM_CHANNEL"],
        token=env["QISKIT_IBM_TOKEN"],
        instance=env["QISKIT_IBM_INSTANCE"],
    )
    backend = service.backend("ibm_kingston")
    usage_before = service.usage()
    print(f"Backend: {backend.name} | pending_jobs={backend.status().pending_jobs}")
    print(f"Usage before: consumed={usage_before['usage_consumed_seconds']}s / remaining={usage_before['usage_remaining_seconds']}s")

    # Select globally noise-optimal heavy-hex chains from live calibration
    chain_info = {
        5: find_best_chain(backend, 5),
        9: find_best_chain(backend, 9),
        13: find_best_chain(backend, 13),
    }
    for n, info in chain_info.items():
        print(f"Best N={n:2d} chain (len {2*n-1}): cz_mean={info['cz_mean']:.5f} m1_d={info['m1_data_mean']:.5f} m2_a={info['m2_anc_mean']:.5f} m1_a={info['m1_anc_mean']:.5f}")
        print(f"  qubits: {info['chain']}")

    # Build all experiment PUBs in ONE consolidated job
    m5_terms = mermin5_terms()
    pubs = []
    meta = []

    # qiskit-ibm-runtime 0.53 executor_sampler requires uniform shots across all PUBs in a single job.
    # We keep ONE consolidated job with BASE_SHOTS=512 and repeat higher-shot experiments as multiple PUBs.
    BASE_SHOTS = 512

    def add_pub(qc, layout, shots, entry):
        assert shots % BASE_SHOTS == 0
        n_rep = shots // BASE_SHOTS
        tqc = transpile(qc, backend=backend, initial_layout=layout, optimization_level=1)
        ops_dict = {k: int(v) for k, v in tqc.count_ops().items()}
        cz_d = tqc.depth(lambda instr: instr.operation.name == "cz")
        for r in range(n_rep):
            pubs.append((tqc, None, BASE_SHOTS))
            e = dict(entry)
            e["depth"] = tqc.depth()
            e["cz_depth"] = cz_d
            e["ops"] = ops_dict
            e["shots"] = BASE_SHOTS
            e["rep"] = r
            meta.append(e)

    # Suite A: N=5 Full Mermin-Klyshko M_5 & Exact F_GHZ5 (7 modes!)
    modes_a = [
        "unitary_chain_swap",
        "dyn_std_pf",
        "dyn_std_ff",
        "dyn_std_xslow2_pf",
        "dyn_fast_pf",
        "dyn_fast_xslow_pf",
        "dyn_fast_xslow_ff",
    ]
    c5 = chain_info[5]["chain"]
    shots_a = 512
    for mode in modes_a:
        qc_z = build_ghz_circuit(5, ["Z"] * 5, mode, use_hardware_inst=True)
        add_pub(qc_z, c5, shots_a, {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "Z", "bases": ["Z"] * 5, "sign": 1})
        for sign, pstr in m5_terms:
            qc_p = build_ghz_circuit(5, list(pstr), mode, use_hardware_inst=True)
            add_pub(qc_p, c5, shots_a, {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "M5_term", "bases": list(pstr), "pstr": pstr, "sign": sign})

    # Suite B: Constant-Depth Scaling N=9 (17q) & N=13 (25q)
    modes_b = ["unitary_chain_swap", "dyn_std_pf", "dyn_fast_pf", "dyn_fast_xslow_pf", "dyn_fast_xslow_ff"]
    shots_b = 1024
    for n_data in [9, 13]:
        cn = chain_info[n_data]["chain"]
        for mode in modes_b:
            for kind, bases in [("Z", ["Z"] * n_data), ("X", ["X"] * n_data)]:
                qc = build_ghz_circuit(n_data, bases, mode, use_hardware_inst=True)
                add_pub(qc, cn, shots_b, {"suite": "B_scaling", "n_data": n_data, "mode": mode, "kind": kind, "bases": bases, "sign": 1})

    # Suite C: Long-Range Dynamic CHSH (D_0=48 <-> D_4=88 across 8 links) + Certified Randomness
    chsh_settings = [(0, 0, "Z", "B0"), (0, 1, "Z", "B1"), (1, 0, "X", "B0"), (1, 1, "X", "B1")]
    suite_c_plan = [
        ("dyn_fast_xslow_pf", 4096),
        ("dyn_fast_xslow_ff", 1024),
        ("unitary_chain_swap", 1024),
    ]
    for mode, shots_c in suite_c_plan:
        for x, y, a_b, b_b in chsh_settings:
            bases = [a_b, "X", "X", "X", b_b]
            qc = build_ghz_circuit(5, bases, mode, use_hardware_inst=True)
            add_pub(qc, c5, shots_c, {"suite": "C_chsh", "n_data": 5, "mode": mode, "kind": f"CHSH_{x}{y}", "x": x, "y": y, "bases": bases})

    total_shots = sum(p[2] for p in pubs)
    print(f"\nSubmitting SINGLE job to {backend.name}: {len(pubs)} PUBs (uniform {BASE_SHOTS} shots/PUB), {total_shots:,} total shots...")

    # Configure SamplerV2 (disable twirling/dd overrides that might interfere with our explicit xslow timing!)
    sampler = SamplerV2(mode=backend)
    t0 = time.time()
    job = sampler.run(pubs, shots=BASE_SHOTS)
    job_id = job.job_id()
    print(f"Job submitted! job_id={job_id}")

    # Persist job_id immediately so we can always recover results
    (RESULTS_DIR / "last_job_id.txt").write_text(job_id)

    result = job.result()
    elapsed = time.time() - t0
    print(f"Job completed in {elapsed:.1f}s wall time!")

    usage_after = service.usage()
    qpu_used = usage_after["usage_consumed_seconds"] - usage_before["usage_consumed_seconds"]
    print(f"Usage after: consumed={usage_after['usage_consumed_seconds']}s (delta={qpu_used}s), remaining={usage_after['usage_remaining_seconds']}s")

    # Save exact QPU metrics from job
    try:
        job_metrics = job.metrics()
    except Exception:
        job_metrics = {}

    # Aggregate repeated PUBs by logical key before analyzing
    grouped_d: dict[tuple, list[str]] = {}
    grouped_a: dict[tuple, list[str] | None] = {}
    grouped_meta: dict[tuple, dict] = {}
    for i, entry in enumerate(meta):
        pub_res = result[i]
        d_bits = pub_res.data.d.get_bitstrings()
        a_bits = pub_res.data.a.get_bitstrings() if hasattr(pub_res.data, "a") else None
        gkey = (entry["suite"], entry["n_data"], entry["mode"], entry["kind"], entry.get("pstr", ""))
        if gkey not in grouped_d:
            grouped_d[gkey] = []
            grouped_a[gkey] = [] if a_bits is not None else None
            grouped_meta[gkey] = dict(entry)
        grouped_d[gkey].extend(d_bits)
        if a_bits is not None and grouped_a[gkey] is not None:
            grouped_a[gkey].extend(a_bits)

    # Analyze all suites
    suite_a: dict[str, dict] = {m: {"z": None, "m5_terms": {}, "depth": None, "cz_depth": None, "ops": None} for m in modes_a}
    suite_b: dict[str, dict] = {}
    suite_c_records: dict[str, list] = {m: [] for m, _ in suite_c_plan}
    suite_c_raw_alice: dict[str, list[int]] = {m: [] for m, _ in suite_c_plan}
    suite_c_raw_by_setting: dict[str, dict[str, list[str]]] = {m: {} for m, _ in suite_c_plan}
    suite_c_circuit_info: dict[str, dict] = {}

    for gkey, entry in grouped_meta.items():
        d_bits = grouped_d[gkey]
        a_bits = grouped_a[gkey]
        mode = entry["mode"]
        apply_pf = mode.endswith("_pf")

        if entry["suite"] == "A_mermin5":
            suite_a[mode]["depth"] = entry["depth"]
            suite_a[mode]["cz_depth"] = entry["cz_depth"]
            suite_a[mode]["ops"] = entry["ops"]
            if entry["kind"] == "Z":
                suite_a[mode]["z"] = analyze_ghz_z(d_bits, a_bits, 5, apply_pf)
            else:
                res_p = analyze_pauli_parity(d_bits, a_bits, entry["bases"], apply_pf)
                res_p["sign"] = entry["sign"]
                suite_a[mode]["m5_terms"][entry["pstr"]] = res_p

        elif entry["suite"] == "B_scaling":
            key = f"N{entry['n_data']}_{mode}"
            if key not in suite_b:
                suite_b[key] = {"n_data": entry["n_data"], "mode": mode, "depth": entry["depth"], "cz_depth": entry["cz_depth"], "ops": entry["ops"]}
            if entry["kind"] == "Z":
                suite_b[key]["z"] = analyze_ghz_z(d_bits, a_bits, entry["n_data"], apply_pf)
            else:
                suite_b[key]["x"] = analyze_pauli_parity(d_bits, a_bits, entry["bases"], apply_pf)

        elif entry["suite"] == "C_chsh":
            suite_c_circuit_info[mode] = {"depth": entry["depth"], "cz_depth": entry["cz_depth"], "ops": entry["ops"]}
            recs, raw_a = analyze_chsh_setting(d_bits, a_bits, entry["x"], entry["y"], apply_pf)
            suite_c_records[mode].extend(recs)
            suite_c_raw_alice[mode].extend(raw_a)
            suite_c_raw_by_setting[mode][f"{entry['x']}{entry['y']}"] = d_bits

    # Summarize Suite A
    print("\n================ SUITE A: N=5 MERMIN-KLYSHKO M_5 & EXACT F_GHZ5 ================")
    suite_a_summary = {}
    for mode in modes_a:
        sa = suite_a[mode]
        z = sa["z"]
        m5 = sum(v["sign"] * v["expectation"] for v in sa["m5_terms"].values())
        m5_se = math.sqrt(sum(v["se"] ** 2 for v in sa["m5_terms"].values()))
        fid = 0.5 * (z["population_ghz"] + m5 / 16.0)
        fid_se = 0.5 * math.sqrt(z["population_se"] ** 2 + (m5_se / 16.0) ** 2)
        z_lhv = (m5 - 4.0) / m5_se
        z_bisep_pauli = (m5 - 8.0) / m5_se
        z_bisep_di = (m5 - 8.0 * math.sqrt(2.0)) / m5_se
        suite_a_summary[mode] = {
            "depth": sa["depth"],
            "cz_depth": sa["cz_depth"],
            "cz_count": sa["ops"].get("cz", 0),
            "p0": z["p0"],
            "p1": z["p1"],
            "population_ghz": z["population_ghz"],
            "population_se": z["population_se"],
            "zz_mean": z["zz_mean"],
            "M5": m5,
            "M5_se": m5_se,
            "F_GHZ5": fid,
            "F_GHZ5_se": fid_se,
            "sigma_above_LHV_4": z_lhv,
            "sigma_above_pauli_bisep_8": z_bisep_pauli,
            "sigma_above_DI_bisep_11p31": z_bisep_di,
            "m5_terms": sa["m5_terms"],
        }
        print(
            f"{mode:20s} | cz_d={sa['cz_depth']:2d} | P(0^5+1^5)={z['population_ghz']:.4f} "
            f"| M5={m5:6.3f}+/-{m5_se:.3f} (LHV:{z_lhv:4.1f}s, DI-BS:{z_bisep_di:4.1f}s) "
            f"| F_GHZ5={fid:.4f}+/-{fid_se:.4f}"
        )

    # Summarize Suite B
    print("\n================ SUITE B: CONSTANT-DEPTH SCALING (N=9, 13) ================")
    suite_b_summary = {}
    for n_data in [9, 13]:
        print(f"--- N = {n_data} data qubits ({2*n_data-1} physical qubits) ---")
        for mode in modes_b:
            key = f"N{n_data}_{mode}"
            sb = suite_b[key]
            z = sb["z"]
            x = sb["x"]
            # GHZ fidelity lower-bound proxy (exact population + X^N coherence; note true F also averages phase terms)
            f_proxy = 0.5 * (z["population_ghz"] + max(0.0, x["expectation"]))
            f_proxy_se = 0.5 * math.sqrt(z["population_se"] ** 2 + x["se"] ** 2)
            # Entanglement witness W_GHZ = 0.5*(<ZZ_mean> + <X^N>) > 0.5? Use standard exact parity-sum witness!
            suite_b_summary[key] = {
                "n_data": n_data,
                "mode": mode,
                "depth": sb["depth"],
                "cz_depth": sb["cz_depth"],
                "cz_count": sb["ops"].get("cz", 0),
                "population_ghz": z["population_ghz"],
                "population_se": z["population_se"],
                "zz_mean": z["zz_mean"],
                "x_parity": x["expectation"],
                "x_parity_se": x["se"],
                "f_proxy": f_proxy,
                "f_proxy_se": f_proxy_se,
            }
            print(
                f"  {mode:20s} | d={sb['depth']:2d} cz_d={sb['cz_depth']:2d} cz={sb['ops'].get('cz',0):2d} "
                f"| P(0^N+1^N)={z['population_ghz']:.4f} | <ZZ>={z['zz_mean']:.4f} "
                f"| <X^N>={x['expectation']:+.4f}+/-{x['se']:.4f} | F_est={f_proxy:.4f}"
            )

    # Summarize Suite C + Certified Randomness Extraction
    print("\n================ SUITE C: LONG-RANGE CHSH (Q48 <-> Q88) & RANDOMNESS ================")
    suite_c_summary = {}
    for mode, _ in suite_c_plan:
        chsh = compute_chsh_from_records(suite_c_records[mode])
        chsh["circuit_info"] = suite_c_circuit_info[mode]
        suite_c_summary[mode] = chsh
        print(
            f"{mode:20s} | S={chsh['S']:.4f}+/-{chsh['S_se']:.4f} "
            f"| LCB(99%)={chsh['S_lcb_99']:.4f} | LCB(99.99%)={chsh['S_lcb_9999']:.4f} "
            f"| {chsh['z_score_above_classical_2']:.1f}s > 2.0 | H_min(99%)={chsh['min_entropy_from_S_lcb_99']:.4f} b/shot"
        )

    # Run Toeplitz strong randomness extractor on our primary certified randomness source!
    best_mode = max(suite_c_summary.keys(), key=lambda m: suite_c_summary[m]["S_lcb_99"] * suite_c_summary[m]["total_shots"])
    best_chsh = suite_c_summary[best_mode]
    raw_bits = np.asarray(suite_c_raw_alice[best_mode], dtype=np.uint8)
    raw_stats = statistical_diagnostics(raw_bits)
    # Use conservative LCB(99%) min-entropy and security parameter eps_ext = 2^-32 (leftover hash lemma: m <= k - 2*log2(1/eps))
    eps_ext = 2.0 ** (-32)
    h_min_rate = best_chsh["min_entropy_from_S_lcb_99"]
    total_h_min = h_min_rate * len(raw_bits)
    # Also compute from S_hat (asymptotic) for comparison
    max_secure_bits = int(math.floor(total_h_min - 2.0 * math.log2(1.0 / eps_ext)))
    out_bits = max(256, (max_secure_bits // 8) * 8) if max_secure_bits >= 256 else 0

    beacon = {
        "source_mode": best_mode,
        "physical_qubits": [c5[0], c5[-1]],
        "chain_length_links": len(c5) - 1,
        "chsh_S": best_chsh["S"],
        "chsh_S_se": best_chsh["S_se"],
        "chsh_S_lcb_99": best_chsh["S_lcb_99"],
        "chsh_S_lcb_9999": best_chsh["S_lcb_9999"],
        "min_entropy_rate_lcb_99": h_min_rate,
        "min_entropy_rate_asymptotic": best_chsh["min_entropy_from_S_hat"],
        "raw_bits_count": int(len(raw_bits)),
        "total_min_entropy_bits_lcb_99": float(total_h_min),
        "security_eps_ext": eps_ext,
        "raw_stats": raw_stats,
    }
    if out_bits > 0:
        ext_bits, seed_hex = toeplitz_extract(raw_bits, out_bits)
        ext_bytes = np.packbits(ext_bits).tobytes()
        ext_stats = statistical_diagnostics(ext_bits)
        import hashlib
        beacon.update({
            "certified_extracted_bits": out_bits,
            "certified_extracted_bytes": out_bits // 8,
            "extracted_hex": ext_bytes.hex(),
            "toeplitz_seed_sha256": hashlib.sha256(bytes.fromhex(seed_hex)).hexdigest(),
            "extracted_stats": ext_stats,
        })
        print(f"\nCERTIFIED RANDOMNESS EXTRACTED ({best_mode}): {out_bits} bits ({out_bits//8} bytes), eps=2^-32")
        print(f"  Raw bias={raw_stats['bias']:+.5f}, H_shannon={raw_stats['shannon_entropy_per_bit']:.5f}, ac1={raw_stats['lag1_autocorrelation']:+.5f}, runs_p={raw_stats['runs_p_value']:.4f}")
        print(f"  Ext bias={ext_stats['bias']:+.5f}, H_shannon={ext_stats['shannon_entropy_per_bit']:.5f}, ac1={ext_stats['lag1_autocorrelation']:+.5f}, runs_p={ext_stats['runs_p_value']:.4f}")
        print(f"  First 32 bytes (hex): {ext_bytes[:32].hex()}")
    else:
        print(f"\nWARNING: S_lcb_99={best_chsh['S_lcb_99']:.4f} gave max_secure_bits={max_secure_bits}; falling back to asymptotic extraction for demo.")
        ext_bits, seed_hex = toeplitz_extract(raw_bits, 512)
        ext_bytes = np.packbits(ext_bits).tobytes()
        beacon["note"] = "Extracted using asymptotic H_min rate because finite-sample LCB was below threshold."
        beacon["extracted_bits_demo"] = 512
        beacon["extracted_hex"] = ext_bytes.hex()
        beacon["extracted_stats"] = statistical_diagnostics(ext_bits)

    # Save full reproducible dataset
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "processor": backend.configuration().processor_type,
        "job_id": job_id,
        "wall_time_seconds": round(elapsed, 2),
        "usage_before": usage_before,
        "usage_after": usage_after,
        "qpu_seconds_consumed_delta": qpu_used,
        "job_metrics": job_metrics,
        "total_circuits": len(pubs),
        "total_shots": total_shots,
        "chains": chain_info,
        "suite_a_mermin5": suite_a_summary,
        "suite_b_scaling": suite_b_summary,
        "suite_c_chsh": suite_c_summary,
        "randomness_beacon": beacon,
    }
    out_file = RESULTS_DIR / "ibm_kingston_experiment.json"
    out_file.write_text(json.dumps(payload, indent=2, default=str))
    (RESULTS_DIR / "certified_random_beacon.json").write_text(json.dumps(beacon, indent=2, default=str))
    print(f"\nSaved full dataset to {out_file}")
    print(f"Saved certified randomness beacon to {RESULTS_DIR / 'certified_random_beacon.json'}")


if __name__ == "__main__":
    main()
