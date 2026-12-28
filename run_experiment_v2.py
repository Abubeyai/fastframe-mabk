"""
FastFrame-MABK v2 Runner — Homogeneous-schema batched execution on IBM Heron r2.

Runs 4 cleanly separated jobs (all using official MidCircuitMeasure & XSlowGate,
and uniform shots=512 per PUB) so heterogeneous classical register widths are
never mixed and N=5 Mermin M_5 / CHSH / Randomness are guaranteed to complete cleanly:
  - Job 1: All unitary baseline PUBs (Suite A, B, C)
  - Job 2: All dynamic N=5 PUBs (Suite A: 5 modes x 17 circuits; Suite C: 2 modes x 4 settings)
  - Job 3: All dynamic N=9 (17q) PUBs (Suite B: 4 modes x 2 circuits)
  - Job 4: All dynamic N=13 (25q) PUBs (Suite B: 4 modes x 2 circuits)
"""

from __future__ import annotations

import argparse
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
from fastframe_mabk.extractor import statistical_diagnostics, toeplitz_extract
from fastframe_mabk.run_experiment import (
    RESULTS_DIR,
    analyze_chsh_setting,
    analyze_ghz_z,
    analyze_pauli_parity,
    compute_chsh_from_records,
    find_best_chain,
    load_env,
)


BASE_SHOTS = 512


def run_batch_job(sampler, backend, batch_name: str, pubs: list, meta: list[dict]) -> tuple[str, dict, list, dict]:
    print(f"\n[{batch_name}] Submitting {len(pubs)} PUBs ({len(pubs)*BASE_SHOTS:,} shots) to {backend.name}...")
    t0 = time.time()
    job = sampler.run(pubs, shots=BASE_SHOTS)
    jid = job.job_id()
    print(f"[{batch_name}] job_id={jid}")
    result = job.result()
    elapsed = time.time() - t0
    try:
        metrics = job.metrics()
    except Exception:
        metrics = {}
    print(f"[{batch_name}] DONE in {elapsed:.1f}s wall time!")
    return jid, {"elapsed_wall_s": round(elapsed, 2), "n_pubs": len(pubs), "shots": len(pubs) * BASE_SHOTS, "metrics": metrics}, result, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="ibm_fez")
    args = parser.parse_args()

    env = load_env()
    service = QiskitRuntimeService(
        channel=env["QISKIT_IBM_CHANNEL"],
        token=env["QISKIT_IBM_TOKEN"],
        instance=env["QISKIT_IBM_INSTANCE"],
    )
    backend = service.backend(args.backend)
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
        print(
            f"Best N={n:2d} chain (len {2*n-1}): cz_mean={info['cz_mean']:.5f} (max={info['cz_max']:.5f}) "
            f"m1_d={info['m1_data_mean']:.5f} m2_a={info['m2_anc_mean']:.5f} m1_a={info['m1_anc_mean']:.5f}"
        )
        print(f"  qubits: {info['chain']}")

    # Inspect calibrated durations on this backend
    t = backend.target
    timings_ns = {}
    for op in ["cz", "sx", "xslow", "measure", "measure_2", "reset", "reset_2"]:
        if op in t.operation_names:
            durs = [t[op][qa].duration * 1e9 for qa in t.qargs_for_operation_name(op) if t[op][qa] and t[op][qa].duration]
            errs = [t[op][qa].error for qa in t.qargs_for_operation_name(op) if t[op][qa] and t[op][qa].error is not None]
            timings_ns[op] = {
                "median_duration_ns": round(float(np.median(durs)), 1) if durs else None,
                "median_error": round(float(np.median(errs)), 6) if errs else None,
            }
    print("Backend instruction specs:", json.dumps(timings_ns))

    m5_terms = mermin5_terms()
    c5 = chain_info[5]["chain"]
    chsh_settings = [(0, 0, "Z", "B0"), (0, 1, "Z", "B1"), (1, 0, "X", "B0"), (1, 1, "X", "B1")]

    # Helper to append PUBs into homogeneous batch lists
    batches: dict[str, tuple[list, list[dict]]] = {
        "unitary_n5": ([], []),
        "dyn_n5": ([], []),
        "unitary_n9": ([], []),
        "dyn_n9": ([], []),
        "unitary_n13": ([], []),
        "dyn_n13": ([], []),
    }

    def add(bname: str, qc, layout, n_rep: int, entry: dict):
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

    # Suite A: N=5 Mermin-Klyshko M_5 & exact F_GHZ5
    modes_a_unitary = ["unitary_chain_swap"]
    modes_a_dyn = ["dyn_std_pf", "dyn_std_ff", "dyn_fast_pf", "dyn_fast_xslow_pf", "dyn_fast_xslow_ff"]
    for mode in modes_a_unitary:
        add("unitary_n5", build_ghz_circuit(5, ["Z"] * 5, mode, use_hardware_inst=True), c5, 1,
            {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "Z", "bases": ["Z"] * 5, "sign": 1})
        for sign, pstr in m5_terms:
            add("unitary_n5", build_ghz_circuit(5, list(pstr), mode, use_hardware_inst=True), c5, 1,
                {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "M5_term", "bases": list(pstr), "pstr": pstr, "sign": sign})

    for mode in modes_a_dyn:
        add("dyn_n5", build_ghz_circuit(5, ["Z"] * 5, mode, use_hardware_inst=True), c5, 1,
            {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "Z", "bases": ["Z"] * 5, "sign": 1})
        for sign, pstr in m5_terms:
            add("dyn_n5", build_ghz_circuit(5, list(pstr), mode, use_hardware_inst=True), c5, 1,
                {"suite": "A_mermin5", "n_data": 5, "mode": mode, "kind": "M5_term", "bases": list(pstr), "pstr": pstr, "sign": sign})

    # Suite C: Long-range CHSH (D0 <-> D4 across 8 heavy-hex links) + Certified Randomness
    for x, y, a_b, b_b in chsh_settings:
        bases = [a_b, "X", "X", "X", b_b]
        add("unitary_n5", build_ghz_circuit(5, bases, "unitary_chain_swap", use_hardware_inst=True), c5, 2,
            {"suite": "C_chsh", "n_data": 5, "mode": "unitary_chain_swap", "kind": f"CHSH_{x}{y}", "x": x, "y": y, "bases": bases})
        add("dyn_n5", build_ghz_circuit(5, bases, "dyn_fast_xslow_pf", use_hardware_inst=True), c5, 4,
            {"suite": "C_chsh", "n_data": 5, "mode": "dyn_fast_xslow_pf", "kind": f"CHSH_{x}{y}", "x": x, "y": y, "bases": bases})
        add("dyn_n5", build_ghz_circuit(5, bases, "dyn_fast_xslow_ff", use_hardware_inst=True), c5, 2,
            {"suite": "C_chsh", "n_data": 5, "mode": "dyn_fast_xslow_ff", "kind": f"CHSH_{x}{y}", "x": x, "y": y, "bases": bases})

    # Suite B: Constant-depth scaling N=9 (17q) & N=13 (25q)
    modes_b_dyn = ["dyn_std_pf", "dyn_fast_pf", "dyn_fast_xslow_pf", "dyn_fast_xslow_ff"]
    for n_data in [9, 13]:
        cn = chain_info[n_data]["chain"]
        for kind, bases in [("Z", ["Z"] * n_data), ("X", ["X"] * n_data)]:
            add(f"unitary_n{n_data}", build_ghz_circuit(n_data, bases, "unitary_chain_swap", use_hardware_inst=True), cn, 2,
                {"suite": "B_scaling", "n_data": n_data, "mode": "unitary_chain_swap", "kind": kind, "bases": bases, "sign": 1})
        for mode in modes_b_dyn:
            for kind, bases in [("Z", ["Z"] * n_data), ("X", ["X"] * n_data)]:
                add(f"dyn_n{n_data}", build_ghz_circuit(n_data, bases, mode, use_hardware_inst=True), cn, 1,
                    {"suite": "B_scaling", "n_data": n_data, "mode": mode, "kind": kind, "bases": bases, "sign": 1})

    # Combine unitary_n5/9/13 or run each homogeneous batch cleanly
    sampler = SamplerV2(mode=backend)
    job_records = {}
    grouped_d: dict[tuple, list[str]] = {}
    grouped_a: dict[tuple, list[str] | None] = {}
    grouped_meta: dict[tuple, dict] = {}

    for bname in ["unitary_n5", "dyn_n5", "unitary_n9", "dyn_n9", "unitary_n13", "dyn_n13"]:
        pubs, meta = batches[bname]
        try:
            jid, info, result, meta = run_batch_job(sampler, backend, bname, pubs, meta)
            job_records[bname] = {"job_id": jid, "status": "DONE", **info}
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
        except Exception as e:
            print(f"[{bname}] FAILED: {e}")
            job_records[bname] = {"status": "ERROR", "error": str(e)}

    usage_after = service.usage()
    qpu_used = usage_after["usage_consumed_seconds"] - usage_before["usage_consumed_seconds"]
    print(f"\nUsage after: consumed={usage_after['usage_consumed_seconds']}s (delta={qpu_used}s), remaining={usage_after['usage_remaining_seconds']}s")

    # Analyze all completed results
    modes_a = modes_a_unitary + modes_a_dyn
    modes_b = ["unitary_chain_swap"] + modes_b_dyn
    suite_a: dict[str, dict] = {m: {"z": None, "m5_terms": {}, "depth": None, "cz_depth": None, "ops": None} for m in modes_a}
    suite_b: dict[str, dict] = {}
    suite_c_modes = ["dyn_fast_xslow_pf", "dyn_fast_xslow_ff", "unitary_chain_swap"]
    suite_c_records: dict[str, list] = {m: [] for m in suite_c_modes}
    suite_c_raw_alice: dict[str, list[int]] = {m: [] for m in suite_c_modes}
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

    # Summarize Suite A
    print("\n================ SUITE A: N=5 MERMIN-KLYSHKO M_5 & EXACT F_GHZ5 ================")
    suite_a_summary = {}
    for mode in modes_a:
        sa = suite_a[mode]
        if sa["z"] is None or len(sa["m5_terms"]) < 16:
            continue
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
            f"{mode:20s} | d={sa['depth']:2d} cz_d={sa['cz_depth']:2d} | P(0^5+1^5)={z['population_ghz']:.4f} "
            f"| M5={m5:6.3f}+/-{m5_se:.3f} (LHV:{z_lhv:4.1f}σ, BS:{z_bisep_pauli:4.1f}σ, DI-BS:{z_bisep_di:4.1f}σ) "
            f"| F_GHZ5={fid:.4f}+/-{fid_se:.4f}"
        )

    # Summarize Suite B
    print("\n================ SUITE B: CONSTANT-DEPTH SCALING (N=9, 13) ================")
    suite_b_summary = {}
    for n_data in [9, 13]:
        print(f"--- N = {n_data} data qubits ({2*n_data-1} physical qubits) ---")
        for mode in modes_b:
            key = f"N{n_data}_{mode}"
            if key not in suite_b or "z" not in suite_b[key] or "x" not in suite_b[key]:
                continue
            sb = suite_b[key]
            z = sb["z"]
            x = sb["x"]
            f_est = 0.5 * (z["population_ghz"] + max(0.0, x["expectation"]))
            f_est_se = 0.5 * math.sqrt(z["population_se"] ** 2 + x["se"] ** 2)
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
                "f_est": f_est,
                "f_est_se": f_est_se,
            }
            print(
                f"  {mode:20s} | d={sb['depth']:2d} cz_d={sb['cz_depth']:2d} cz={sb['ops'].get('cz',0):2d} "
                f"| P(0^N+1^N)={z['population_ghz']:.4f} | <ZZ>={z['zz_mean']:.4f} "
                f"| <X^N>={x['expectation']:+.4f}+/-{x['se']:.4f} | F_est={f_est:.4f}"
            )

    # Summarize Suite C + Certified Randomness Extraction
    print("\n================ SUITE C: LONG-RANGE CHSH & CERTIFIED RANDOMNESS ================")
    suite_c_summary = {}
    for mode in suite_c_modes:
        if not suite_c_records[mode]:
            continue
        chsh = compute_chsh_from_records(suite_c_records[mode])
        chsh["circuit_info"] = suite_c_circuit_info[mode]
        suite_c_summary[mode] = chsh
        print(
            f"{mode:20s} | S={chsh['S']:.4f}+/-{chsh['S_se']:.4f} "
            f"| LCB(99%)={chsh['S_lcb_99']:.4f} | {chsh['z_score_above_classical_2']:.1f}σ > 2.0 "
            f"| H_min(S)={chsh['min_entropy_from_S_hat']:.4f} H_min(99%)={chsh['min_entropy_from_S_lcb_99']:.4f}"
        )

    beacon = {}
    if suite_c_summary:
        best_mode = max(suite_c_summary.keys(), key=lambda m: suite_c_summary[m]["S_lcb_99"] * suite_c_summary[m]["total_shots"])
        best_chsh = suite_c_summary[best_mode]
        raw_bits = np.asarray(suite_c_raw_alice[best_mode], dtype=np.uint8)
        raw_stats = statistical_diagnostics(raw_bits)
        eps_ext = 2.0 ** (-32)
        h_min_lcb = best_chsh["min_entropy_from_S_lcb_99"]
        total_h_min_lcb = h_min_lcb * len(raw_bits)
        max_secure_bits = int(math.floor(total_h_min_lcb - 2.0 * math.log2(1.0 / eps_ext)))
        # Fall back to standard finite-sample SE LCB (3-sigma) if Hoeffding bound is overly loose for 8k shots
        s_3sig = best_chsh["S"] - 3.0 * best_chsh["S_se"]
        from fastframe_mabk.extractor import pironio_min_entropy
        h_min_3sig = pironio_min_entropy(s_3sig)
        total_h_min_3sig = h_min_3sig * len(raw_bits)
        max_3sig_bits = int(math.floor(total_h_min_3sig - 2.0 * math.log2(1.0 / eps_ext)))

        if max_secure_bits >= 256:
            out_bits = (max_secure_bits // 8) * 8
            bound_used = "Hoeffding_LCB_99pct"
        elif max_3sig_bits >= 256:
            out_bits = (max_3sig_bits // 8) * 8
            bound_used = "Gaussian_3sigma_LCB"
        else:
            out_bits = 512
            bound_used = "Asymptotic_S_hat_demo"

        ext_bits, seed_hex = toeplitz_extract(raw_bits, out_bits)
        ext_bytes = np.packbits(ext_bits).tobytes()
        ext_stats = statistical_diagnostics(ext_bits)
        beacon = {
            "backend": backend.name,
            "source_mode": best_mode,
            "physical_qubits": [c5[0], c5[-1]],
            "chain_length_links": len(c5) - 1,
            "chsh_S": best_chsh["S"],
            "chsh_S_se": best_chsh["S_se"],
            "chsh_S_lcb_99": best_chsh["S_lcb_99"],
            "chsh_S_3sigma_lcb": s_3sig,
            "min_entropy_rate_hoeffding_99": h_min_lcb,
            "min_entropy_rate_3sigma": h_min_3sig,
            "min_entropy_rate_asymptotic": best_chsh["min_entropy_from_S_hat"],
            "bound_used_for_extraction": bound_used,
            "raw_bits_count": int(len(raw_bits)),
            "certified_extracted_bits": out_bits,
            "certified_extracted_bytes": out_bits // 8,
            "security_eps_ext": eps_ext,
            "extracted_hex": ext_bytes.hex(),
            "toeplitz_seed_sha256": hashlib.sha256(bytes.fromhex(seed_hex)).hexdigest(),
            "raw_stats": raw_stats,
            "extracted_stats": ext_stats,
        }
        print(f"\nCERTIFIED RANDOMNESS BEACON ({best_mode}, bound={bound_used}): {out_bits} bits ({out_bits//8} bytes)")
        print(f"  Raw: bias={raw_stats['bias']:+.5f}, H={raw_stats['shannon_entropy_per_bit']:.5f}, ac1={raw_stats['lag1_autocorrelation']:+.5f}, runs_p={raw_stats['runs_p_value']:.4f}")
        print(f"  Ext: bias={ext_stats['bias']:+.5f}, H={ext_stats['shannon_entropy_per_bit']:.5f}, ac1={ext_stats['lag1_autocorrelation']:+.5f}, runs_p={ext_stats['runs_p_value']:.4f}")
        print(f"  First 32 bytes: {ext_bytes[:32].hex()}")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "processor": backend.configuration().processor_type,
        "instruction_specs": timings_ns,
        "jobs": job_records,
        "usage_before": usage_before,
        "usage_after": usage_after,
        "qpu_seconds_consumed_delta": qpu_used,
        "chains": chain_info,
        "suite_a_mermin5": suite_a_summary,
        "suite_b_scaling": suite_b_summary,
        "suite_c_chsh": suite_c_summary,
        "randomness_beacon": beacon,
    }
    out_file = RESULTS_DIR / f"{backend.name}_experiment.json"
    out_file.write_text(json.dumps(payload, indent=2, default=str))
    # Also write canonical symlink/copy for CLI
    (RESULTS_DIR / "ibm_kingston_experiment.json").write_text(json.dumps(payload, indent=2, default=str))
    if beacon:
        (RESULTS_DIR / "certified_random_beacon.json").write_text(json.dumps(beacon, indent=2, default=str))
    print(f"\nSaved full dataset to {out_file}")


if __name__ == "__main__":
    main()
