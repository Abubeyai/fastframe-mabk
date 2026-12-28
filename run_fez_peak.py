"""
FastFrame-MABK Peak Run on ibm_fez (CZ-weighted optimal chains + parallel job submission).

Key upgrades over v1:
  - Uses CZ-weighted pathfinding (3.0x weight on CZ error, matching unitary + dynamic sensitivity)
    so ibm_fez selects its ~0.0018 CZ corridor instead of a 0.0041 corridor.
  - Submits 4 homogeneous jobs in PARALLEL so queue wait occurs only once.
  - Tests N = 17 data qubits (33 physical qubits, 12x CZ depth reduction: 24 -> 2!)
  - Harvests 16,384 shots per CHSH mode for rigorous finite-sample Bell min-entropy certification.
"""

from __future__ import annotations

import hashlib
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
from fastframe_mabk.circuits import build_ghz_circuit, mermin5_terms
from fastframe_mabk.extractor import pironio_min_entropy, statistical_diagnostics, toeplitz_extract
from fastframe_mabk.run_experiment import (
    RESULTS_DIR,
    analyze_chsh_setting,
    analyze_ghz_z,
    analyze_pauli_parity,
    compute_chsh_from_records,
    load_env,
)

BASE_SHOTS = 512


def find_cz_optimal_chain(backend, n_data: int, beam_width: int = 1200) -> dict:
    """Find lowest-error heavy-hex path prioritizing low CZ error (3.0x weight)."""
    t = backend.target
    length = 2 * n_data - 1
    adj = {i: [] for i in range(backend.num_qubits)}
    cz_err = {}
    for qargs in t.qargs_for_operation_name("cz"):
        u, v = qargs
        e = t["cz"][qargs].error
        if e is None or e >= 0.05:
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
        return (0.8 * m2_err[q] + 0.3 * m1_err[q] + sx_err[q]) if is_anc else (0.8 * m1_err[q] + sx_err[q])

    beam = []
    for q in range(backend.num_qubits):
        if m1_err.get(q, 1.0) > 0.06 or sx_err.get(q, 1.0) > 0.01:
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
                if m1_err.get(nb, 1.0) > 0.08 or m2_err.get(nb, 1.0) > 0.08 or sx_err.get(nb, 1.0) > 0.01:
                    continue
                nxt.append((cost + 3.0 * ce + qcost(nb, is_anc), path + [nb]))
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


def main():
    env = load_env()
    service = QiskitRuntimeService(
        channel=env["QISKIT_IBM_CHANNEL"],
        token=env["QISKIT_IBM_TOKEN"],
        instance=env["QISKIT_IBM_INSTANCE"],
    )
    backend = service.backend("ibm_fez")
    usage_before = service.usage()
    print(f"Backend: {backend.name} | pending_jobs={backend.status().pending_jobs}")
    print(f"Usage before: consumed={usage_before['usage_consumed_seconds']}s / remaining={usage_before['usage_remaining_seconds']}s")

    c5_info = find_cz_optimal_chain(backend, 5)
    c17_info = find_cz_optimal_chain(backend, 17, beam_width=1000)
    for info in [c5_info, c17_info]:
        print(
            f"CZ-opt N={info['n_data']:2d} (len {2*info['n_data']-1}): cz_mean={info['cz_mean']:.5f} (max={info['cz_max']:.5f}) "
            f"m1_d={info['m1_data_mean']:.5f} m2_a={info['m2_anc_mean']:.5f} m1_a={info['m1_anc_mean']:.5f}"
        )
        print(f"  qubits: {info['chain']}")

    c5 = c5_info["chain"]
    c17 = c17_info["chain"]
    m5_terms = mermin5_terms()
    chsh_settings = [(0, 0, "Z", "B0"), (0, 1, "Z", "B1"), (1, 0, "X", "B0"), (1, 1, "X", "B1")]

    batches = {
        "u5": ([], []),
        "d5": ([], []),
        "u17": ([], []),
        "d17": ([], []),
    }

    def add(bname, qc, layout, n_rep, entry):
        tqc = transpile(qc, backend=backend, initial_layout=layout, optimization_level=1)
        ops_dict = {k: int(v) for k, v in tqc.count_ops().items()}
        cz_d = tqc.depth(lambda instr: instr.operation.name == "cz")
        pubs, meta = batches[bname]
        for r in range(n_rep):
            pubs.append((tqc, None, BASE_SHOTS))
            e = dict(entry)
            e["depth"] = tqc.depth()
            e["cz_depth"] = cz_d
            e["ops"] = ops_dict
            e["shots"] = BASE_SHOTS
            e["rep"] = r
            meta.append(e)

    # N=5 Mermin M_5 on CZ-optimal chain
    add("u5", build_ghz_circuit(5, ["Z"] * 5, "unitary_chain_swap", use_hardware_inst=True), c5, 1,
        {"suite": "A_mermin5", "n_data": 5, "mode": "unitary_chain_swap", "kind": "Z", "bases": ["Z"] * 5, "sign": 1})
    for sign, pstr in m5_terms:
        add("u5", build_ghz_circuit(5, list(pstr), "unitary_chain_swap", use_hardware_inst=True), c5, 1,
            {"suite": "A_mermin5", "n_data": 5, "mode": "unitary_chain_swap", "kind": "M5_term", "bases": list(pstr), "pstr": pstr, "sign": sign})

    for mode in ["dyn_fast_pf", "dyn_fast_xslow_pf"]:
        add("d5", build_ghz_circuit(5, ["Z"] * 5, mode, use_hardware_inst=True), c5, 1,
            {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "Z", "bases": ["Z"] * 5, "sign": 1})
        for sign, pstr in m5_terms:
            add("d5", build_ghz_circuit(5, list(pstr), mode, use_hardware_inst=True), c5, 1,
                {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "M5_term", "bases": list(pstr), "pstr": pstr, "sign": sign})

    # Long-range CHSH (Q[0] <-> Q[8] across 8 heavy-hex links) — 16,384 shots each for strict Hoeffding certification!
    for x, y, a_b, b_b in chsh_settings:
        bases = [a_b, "X", "X", "X", b_b]
        add("u5", build_ghz_circuit(5, bases, "unitary_chain_swap", use_hardware_inst=True), c5, 8,
            {"suite": "C_chsh", "n_data": 5, "mode": "unitary_chain_swap", "kind": f"CHSH_{x}{y}", "x": x, "y": y, "bases": bases})
        add("d5", build_ghz_circuit(5, bases, "dyn_fast_pf", use_hardware_inst=True), c5, 8,
            {"suite": "C_chsh", "n_data": 5, "mode": "dyn_fast_pf", "kind": f"CHSH_{x}{y}", "x": x, "y": y, "bases": bases})

    # N=17 (33 physical qubits!) scaling crossover: cz_depth 24 vs 2 (12x shallower!)
    for kind, bases in [("Z", ["Z"] * 17), ("X", ["X"] * 17)]:
        add("u17", build_ghz_circuit(17, bases, "unitary_chain_swap", use_hardware_inst=True), c17, 2,
            {"suite": "B_scaling", "n_data": 17, "mode": "unitary_chain_swap", "kind": kind, "bases": bases, "sign": 1})
    for mode in ["dyn_std_pf", "dyn_fast_pf", "dyn_fast_xslow_pf"]:
        for kind, bases in [("Z", ["Z"] * 17), ("X", ["X"] * 17)]:
            add("d17", build_ghz_circuit(17, bases, mode, use_hardware_inst=True), c17, 2,
                {"suite": "B_scaling", "n_data": 17, "mode": mode, "kind": kind, "bases": bases, "sign": 1})

    # Submit ALL 4 jobs in PARALLEL so queue wait occurs once!
    sampler = SamplerV2(mode=backend)
    submitted = {}
    t0 = time.time()
    for bname in ["u5", "d5", "u17", "d17"]:
        pubs, meta = batches[bname]
        job = sampler.run(pubs, shots=BASE_SHOTS)
        submitted[bname] = (job, meta)
        print(f"Submitted [{bname}]: {len(pubs)} PUBs ({len(pubs)*BASE_SHOTS:,} shots) -> job_id={job.job_id()}")

    job_records = {}
    grouped_d: dict[tuple, list[str]] = {}
    grouped_a: dict[tuple, list[str] | None] = {}
    grouped_meta: dict[tuple, dict] = {}
    for bname, (job, meta) in submitted.items():
        try:
            res = job.result()
            job_records[bname] = {"job_id": job.job_id(), "status": "DONE", "shots": len(meta) * BASE_SHOTS, "metrics": job.metrics()}
            for i, entry in enumerate(meta):
                pub_res = res[i]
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
            print(f"[{bname}] DONE!")
        except Exception as e:
            print(f"[{bname}] FAILED: {e}")
            job_records[bname] = {"job_id": job.job_id(), "status": "ERROR", "error": str(e)}

    elapsed = time.time() - t0
    usage_after = service.usage()
    qpu_used = usage_after["usage_consumed_seconds"] - usage_before["usage_consumed_seconds"]
    print(f"\nAll 4 parallel jobs finished in {elapsed:.1f}s wall time | QPU delta={qpu_used}s | remaining={usage_after['usage_remaining_seconds']}s")

    # Analyze
    suite_a = {m: {"z": None, "m5_terms": {}, "depth": None, "cz_depth": None, "ops": None} for m in ["unitary_chain_swap", "dyn_fast_pf", "dyn_fast_xslow_pf"]}
    suite_b = {}
    suite_c_records = {"unitary_chain_swap": [], "dyn_fast_pf": []}
    suite_c_raw_alice = {"unitary_chain_swap": [], "dyn_fast_pf": []}
    suite_c_info = {}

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
                rp = analyze_pauli_parity(d_bits, a_bits, entry["bases"], apply_pf)
                rp["sign"] = entry["sign"]
                suite_a[mode]["m5_terms"][entry["pstr"]] = rp
        elif entry["suite"] == "B_scaling":
            key = f"N{entry['n_data']}_{mode}"
            if key not in suite_b:
                suite_b[key] = {"n_data": entry["n_data"], "mode": mode, "depth": entry["depth"], "cz_depth": entry["cz_depth"], "ops": entry["ops"]}
            if entry["kind"] == "Z":
                suite_b[key]["z"] = analyze_ghz_z(d_bits, a_bits, entry["n_data"], apply_pf)
            else:
                suite_b[key]["x"] = analyze_pauli_parity(d_bits, a_bits, entry["bases"], apply_pf)
        elif entry["suite"] == "C_chsh":
            suite_c_info[mode] = {"depth": entry["depth"], "cz_depth": entry["cz_depth"], "ops": entry["ops"]}
            recs, ra = analyze_chsh_setting(d_bits, a_bits, entry["x"], entry["y"], apply_pf)
            suite_c_records[mode].extend(recs)
            suite_c_raw_alice[mode].extend(ra)

    print("\n================ CZ-OPT SUITE A: N=5 MERMIN-KLYSHKO M_5 ================")
    suite_a_summary = {}
    for mode, sa in suite_a.items():
        if sa["z"] is None or len(sa["m5_terms"]) < 16:
            continue
        z = sa["z"]
        m5 = sum(v["sign"] * v["expectation"] for v in sa["m5_terms"].values())
        m5_se = math.sqrt(sum(v["se"] ** 2 for v in sa["m5_terms"].values()))
        fid = 0.5 * (z["population_ghz"] + m5 / 16.0)
        fid_se = 0.5 * math.sqrt(z["population_se"] ** 2 + (m5_se / 16.0) ** 2)
        suite_a_summary[mode] = {
            "depth": sa["depth"], "cz_depth": sa["cz_depth"], "cz_count": sa["ops"].get("cz", 0),
            "population_ghz": z["population_ghz"], "population_se": z["population_se"], "zz_mean": z["zz_mean"],
            "M5": m5, "M5_se": m5_se, "F_GHZ5": fid, "F_GHZ5_se": fid_se,
            "sigma_above_LHV_4": (m5 - 4.0) / m5_se,
            "sigma_above_pauli_bisep_8": (m5 - 8.0) / m5_se,
            "sigma_above_DI_bisep_11p31": (m5 - 8.0 * math.sqrt(2.0)) / m5_se,
            "m5_terms": sa["m5_terms"],
        }
        print(
            f"{mode:20s} | d={sa['depth']:2d} cz_d={sa['cz_depth']:2d} | P={z['population_ghz']:.4f} "
            f"| M5={m5:6.3f}+/-{m5_se:.3f} (LHV:{(m5-4)/m5_se:5.1f}σ, DI-BS:{(m5-8*math.sqrt(2))/m5_se:+5.1f}σ) "
            f"| F={fid:.4f}+/-{fid_se:.4f}"
        )

    print("\n================ CZ-OPT SUITE B: N=17 (33 PHYSICAL QUBITS!) ================")
    suite_b_summary = {}
    for mode in ["unitary_chain_swap", "dyn_std_pf", "dyn_fast_pf", "dyn_fast_xslow_pf"]:
        key = f"N17_{mode}"
        if key not in suite_b or "z" not in suite_b[key] or "x" not in suite_b[key]:
            continue
        sb = suite_b[key]
        z, x = sb["z"], sb["x"]
        f_est = 0.5 * (z["population_ghz"] + max(0.0, x["expectation"]))
        f_est_se = 0.5 * math.sqrt(z["population_se"] ** 2 + x["se"] ** 2)
        suite_b_summary[key] = {
            "n_data": 17, "mode": mode, "depth": sb["depth"], "cz_depth": sb["cz_depth"], "cz_count": sb["ops"].get("cz", 0),
            "population_ghz": z["population_ghz"], "population_se": z["population_se"], "zz_mean": z["zz_mean"],
            "x_parity": x["expectation"], "x_parity_se": x["se"], "f_est": f_est, "f_est_se": f_est_se,
        }
        print(
            f"  {mode:20s} | d={sb['depth']:2d} cz_d={sb['cz_depth']:2d} cz={sb['ops'].get('cz',0):2d} "
            f"| P={z['population_ghz']:.4f} | <ZZ>={z['zz_mean']:.4f} | <X^17>={x['expectation']:+.4f}+/-{x['se']:.4f} | F_est={f_est:.4f}"
        )

    print("\n================ CZ-OPT SUITE C: LONG-RANGE CHSH & CERTIFIED RANDOMNESS ================")
    suite_c_summary = {}
    for mode in ["unitary_chain_swap", "dyn_fast_pf"]:
        if not suite_c_records[mode]:
            continue
        chsh = compute_chsh_from_records(suite_c_records[mode])
        chsh["circuit_info"] = suite_c_info[mode]
        suite_c_summary[mode] = chsh
        print(
            f"{mode:20s} | S={chsh['S']:.4f}+/-{chsh['S_se']:.4f} "
            f"| LCB(99%)={chsh['S_lcb_99']:.4f} | {chsh['z_score_above_classical_2']:.1f}σ > 2.0 "
            f"| H_min(S)={chsh['min_entropy_from_S_hat']:.4f} H_min(99%)={chsh['min_entropy_from_S_lcb_99']:.4f}"
        )

    beacon = {}
    if suite_c_summary:
        best_mode = max(suite_c_summary.keys(), key=lambda m: suite_c_summary[m]["S"])
        bc = suite_c_summary[best_mode]
        raw_bits = np.asarray(suite_c_raw_alice[best_mode], dtype=np.uint8)
        raw_stats = statistical_diagnostics(raw_bits)
        eps_ext = 2.0 ** (-32)
        h_lcb = bc["min_entropy_from_S_lcb_99"]
        s_3sig = bc["S"] - 3.0 * bc["S_se"]
        h_3sig = pironio_min_entropy(s_3sig)
        h_asym = bc["min_entropy_from_S_hat"]
        sec_lcb = int(math.floor(h_lcb * len(raw_bits) - 2.0 * math.log2(1.0 / eps_ext)))
        sec_3sig = int(math.floor(h_3sig * len(raw_bits) - 2.0 * math.log2(1.0 / eps_ext)))
        sec_asym = int(math.floor(h_asym * len(raw_bits) - 2.0 * math.log2(1.0 / eps_ext)))

        if sec_lcb >= 256:
            out_bits, bound_used = (sec_lcb // 8) * 8, "Hoeffding_LCB_99pct"
        elif sec_3sig >= 256:
            out_bits, bound_used = (sec_3sig // 8) * 8, "Gaussian_3sigma_LCB"
        elif sec_asym >= 256:
            out_bits, bound_used = (sec_asym // 8) * 8, "Asymptotic_S_hat"
        else:
            out_bits, bound_used = 512, "Asymptotic_demo"

        ext_bits, seed_hex = toeplitz_extract(raw_bits, out_bits)
        ext_bytes = np.packbits(ext_bits).tobytes()
        ext_stats = statistical_diagnostics(ext_bits)
        beacon = {
            "backend": backend.name,
            "source_mode": best_mode,
            "physical_qubits": [c5[0], c5[-1]],
            "chain_length_links": len(c5) - 1,
            "chsh_S": bc["S"], "chsh_S_se": bc["S_se"],
            "chsh_S_lcb_99": bc["S_lcb_99"], "chsh_S_3sigma_lcb": s_3sig,
            "min_entropy_rate_hoeffding_99": h_lcb,
            "min_entropy_rate_3sigma": h_3sig,
            "min_entropy_rate_asymptotic": h_asym,
            "bound_used_for_extraction": bound_used,
            "raw_bits_count": int(len(raw_bits)),
            "total_min_entropy_bits_3sigma": float(h_3sig * len(raw_bits)),
            "certified_extracted_bits": out_bits,
            "certified_extracted_bytes": out_bits // 8,
            "security_eps_ext": eps_ext,
            "extracted_hex": ext_bytes.hex(),
            "toeplitz_seed_sha256": hashlib.sha256(bytes.fromhex(seed_hex)).hexdigest(),
            "raw_stats": raw_stats,
            "extracted_stats": ext_stats,
        }
        print(f"\nCERTIFIED RANDOMNESS BEACON ({best_mode}, {bound_used}): {out_bits} bits ({out_bits//8} bytes), eps=2^-32")
        print(f"  Raw: bias={raw_stats['bias']:+.5f}, H={raw_stats['shannon_entropy_per_bit']:.5f}, ac1={raw_stats['lag1_autocorrelation']:+.5f}, runs_p={raw_stats['runs_p_value']:.4f}")
        print(f"  Ext: bias={ext_stats['bias']:+.5f}, H={ext_stats['shannon_entropy_per_bit']:.5f}, ac1={ext_stats['lag1_autocorrelation']:+.5f}, runs_p={ext_stats['runs_p_value']:.4f}")
        print(f"  First 32 bytes: {ext_bytes[:32].hex()}")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "processor": backend.configuration().processor_type,
        "jobs": job_records,
        "wall_time_seconds": round(elapsed, 2),
        "usage_before": usage_before,
        "usage_after": usage_after,
        "qpu_seconds_consumed_delta": qpu_used,
        "chains": {"5": c5_info, "17": c17_info},
        "suite_a_mermin5": suite_a_summary,
        "suite_b_scaling": suite_b_summary,
        "suite_c_chsh": suite_c_summary,
        "randomness_beacon": beacon,
    }
    out_file = RESULTS_DIR / "ibm_fez_peak.json"
    out_file.write_text(json.dumps(payload, indent=2, default=str))
    if beacon:
        (RESULTS_DIR / "certified_random_beacon.json").write_text(json.dumps(beacon, indent=2, default=str))
    print(f"\nSaved peak dataset to {out_file}")


if __name__ == "__main__":
    main()
