"""
FastFrame-MABK reusable CLI & API.

Allows anyone to:
  1. Inspect the latest IBM Heron r2 hardware experiment results.
  2. Draw certified quantum random bytes / keys / integers / UUID-like tokens
     from the hardware-certified randomness beacon.
  3. Generate custom constant-depth GHZ + fast-MCM (`measure_2` + `xslow`) circuits
     in OpenQASM 3 for reuse in other quantum workflows.
  4. Verify or re-run the Toeplitz extractor on raw hardware bitstrings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastframe_mabk.circuits import build_ghz_circuit, mermin5_terms

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def cmd_beacon(args):
    beacon_file = RESULTS_DIR / "certified_random_beacon.json"
    if not beacon_file.exists():
        print("Error: certified_random_beacon.json not found yet. Run run_experiment.py first.")
        sys.exit(1)
    data = json.loads(beacon_file.read_text())
    raw_hex = data["extracted_hex"]
    raw_bytes = bytes.fromhex(raw_hex)
    n_bytes = min(args.bytes, len(raw_bytes))
    slice_bytes = raw_bytes[args.offset : args.offset + n_bytes]
    if args.format == "hex":
        print(slice_bytes.hex())
    elif args.format == "int":
        print(int.from_bytes(slice_bytes, "big"))
    elif args.format == "info":
        print(json.dumps({
            "backend": data.get("backend"),
            "source_mode": data["source_mode"],
            "qubits": data["physical_qubits"],
            "chsh_S": round(data["chsh_S"], 4),
            "chsh_S_se": round(data["chsh_S_se"], 4),
            "chsh_S_3sigma_lcb": round(data.get("chsh_S_3sigma_lcb", 0.0), 4),
            "min_entropy_rate_3sigma": round(data.get("min_entropy_rate_3sigma", 0.0), 4),
            "min_entropy_rate_asymptotic": round(data.get("min_entropy_rate_asymptotic", 0.0), 4),
            "bound_used": data.get("bound_used_for_extraction"),
            "security_eps_ext": data.get("security_eps_ext"),
            "available_bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }, indent=2))


def cmd_qasm(args):
    bases = list(args.bases.upper()) if args.bases else ["X"] * args.n_data
    qc = build_ghz_circuit(args.n_data, bases, args.mode, use_hardware_inst=args.hardware_inst)
    from qiskit import qasm3
    print(qasm3.dumps(qc))


def cmd_summary(args):
    exp_file = RESULTS_DIR / "ibm_kingston_experiment.json"
    if not exp_file.exists():
        print("Error: ibm_kingston_experiment.json not found yet.")
        sys.exit(1)
    d = json.loads(exp_file.read_text())
    print(f"Backend: {d['backend']} | Job ID: {d['job_id']} | QPU time: {d['qpu_seconds_consumed_delta']}s | Shots: {d['total_shots']:,}")
    print("\n--- Suite A: N=5 Mermin-Klyshko M_5 & Exact GHZ Fidelity ---")
    for mode, v in d["suite_a_mermin5"].items():
        print(f"  {mode:20s} | M5={v['M5']:6.3f}+/-{v['M5_se']:.3f} | F={v['F_GHZ5']:.4f}+/-{v['F_GHZ5_se']:.4f} | LHV:{v['sigma_above_LHV_4']:4.1f}σ | DI-BS:{v['sigma_above_DI_bisep_11p31']:4.1f}σ")
    print("\n--- Suite C: Long-Range CHSH ---")
    for mode, v in d["suite_c_chsh"].items():
        print(f"  {mode:20s} | S={v['S']:.4f}+/-{v['S_se']:.4f} | LCB99={v['S_lcb_99']:.4f} | {v['z_score_above_classical_2']:.1f}σ > 2.0")


def main():
    p = argparse.ArgumentParser(description="FastFrame-MABK Quantum Toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("beacon", help="Read certified quantum random bytes from the latest hardware beacon")
    pb.add_argument("--bytes", type=int, default=32)
    pb.add_argument("--offset", type=int, default=0)
    pb.add_argument("--format", choices=["hex", "int", "info"], default="hex")
    pb.set_defaults(func=cmd_beacon)

    pq = sub.add_parser("qasm", help="Export a FastFrame-MABK circuit as OpenQASM 3")
    pq.add_argument("--n-data", type=int, default=5)
    pq.add_argument("--mode", default="dyn_fast_xslow_ff")
    pq.add_argument("--bases", default=None)
    pq.add_argument("--hardware-inst", action="store_true")
    pq.set_defaults(func=cmd_qasm)

    ps = sub.add_parser("summary", help="Print experiment summary")
    ps.set_defaults(func=cmd_summary)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
