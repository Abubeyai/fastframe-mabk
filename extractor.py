"""
Device-Independent Bell Min-Entropy Bounding & Toeplitz Strong Randomness Extractor.

Uses the exact Pironio et al. (Nature 2010) / Acin-Massar-Pironio bound relating
the observed CHSH score S to the worst-case conditional min-entropy per round:

    H_min(A | E) >= -log2( (1 + sqrt(2 - (S_lcb / 2)^2)) / 2 )

and applies a binary Toeplitz matrix universal_2 hash extractor to raw hardware
measurement outcomes to produce cryptographically extracted random bytes, along
with NIST-inspired statistical sanity diagnostics.
"""

from __future__ import annotations

import hashlib
import math
import secrets
from dataclasses import dataclass

import numpy as np


def pironio_min_entropy(chsh_score: float) -> float:
    """Lower bound on conditional min-entropy H_min(A|E) in bits per round.

    Args:
        chsh_score: Lower confidence bound S_lcb on the CHSH parameter S.
                    Returns 0.0 for S_lcb <= 2.0 (no Bell violation),
                    and 1.0 at the Tsirelson bound S_lcb = 2*sqrt(2).
    """
    if chsh_score <= 2.0:
        return 0.0
    s_clipped = min(chsh_score, 2.0 * math.sqrt(2.0))
    inside = max(0.0, 2.0 - (s_clipped / 2.0) ** 2)
    p_guess = 0.5 * (1.0 + math.sqrt(inside))
    return max(0.0, -math.log2(p_guess))


def chsh_hoefffding_lcb(
    s_hat: float,
    counts_per_setting: list[int],
    delta: float = 1e-4,
) -> float:
    """Finite-sample lower confidence bound on CHSH using Hoeffding's inequality.

    Each term E_{xy} in {-1, +1} is estimated from n_{xy} independent shots with
    range width 2. By union bound over 4 settings, failure probability <= delta:
        |E_{xy} - E_hat_{xy}| <= sqrt(2 * ln(8 / delta) / n_{xy})
    """
    eps = sum(math.sqrt(2.0 * math.log(8.0 / delta) / max(n, 1)) for n in counts_per_setting)
    return s_hat - eps


def toeplitz_extract(raw_bits: np.ndarray, out_bits: int, seed_hex: str | None = None) -> tuple[np.ndarray, str]:
    """Apply a binary Toeplitz matrix strong randomness extractor over GF(2).

    Given an n-bit source vector x with min-entropy k >= out_bits + 2*log2(1/eps_ext),
    and a uniformly random (n + m - 1)-bit seed defining the Toeplitz matrix T in {0,1}^{m x n},
    output y = T x (mod 2) is eps_ext-close in trace distance to uniform U_m.

    Uses FFT-based convolution mod 2 for O((n + m) log(n + m)) speed (exact integer arithmetic).
    """
    raw = np.asarray(raw_bits, dtype=np.uint8).ravel()
    n = raw.size
    m = int(out_bits)
    if m <= 0 or m > n:
        raise ValueError(f"out_bits ({m}) must satisfy 1 <= out_bits <= len(raw_bits) ({n})")

    seed_len = n + m - 1
    seed_bytes_len = (seed_len + 7) // 8
    if seed_hex is None:
        seed_bytes = secrets.token_bytes(seed_bytes_len)
        seed_hex = seed_bytes.hex()
    else:
        seed_bytes = bytes.fromhex(seed_hex)
        if len(seed_bytes) < seed_bytes_len:
            raise ValueError("Provided seed_hex is too short for Toeplitz dimensions")

    seed_bits = np.unpackbits(np.frombuffer(seed_bytes, dtype=np.uint8))[:seed_len].astype(np.float64)

    # First column: seed_bits[0..m-1], first row: seed_bits[m-1..m+n-2]
    # Note: T[i, j] = seed_bits[m - 1 + j - i] = c[i - j]
    # So (T x)[i] = sum_j seed_bits[m - 1 + j - i] * x[j] = sum_j seed_bits[m - 1 + j - i] * x_rev[n - 1 - j]
    # Direct exact convolution with reversed raw vector:
    x_rev = raw[::-1].astype(np.float64)
    # Using FFT of size next power of 2; max exact integer value <= n < 2^20 << 2^53 (float64 exact!)
    conv_len = 1 << (n + seed_len - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(seed_bits, conv_len) * np.fft.rfft(x_rev, conv_len), conv_len)
    # Index for T[i, j] * x[j]:
    # In conv[k] = sum_{u+v=k} seed_bits[u] * x_rev[v], setting u = m-1+j-i and v = n-1-j gives k = n + m - 2 - i
    indices = (n + m - 2) - np.arange(m)
    out = (np.rint(conv[indices]).astype(np.int64) & 1).astype(np.uint8)

    # Quick spot-check against exact matrix dot for first 8 rows (paranoid correctness check)
    for i in range(min(8, m)):
        expected = int(np.dot(seed_bits[m - 1 - i : m - 1 - i + n].astype(np.int64), raw.astype(np.int64))) & 1
        assert out[i] == expected, f"Toeplitz FFT mismatch at row {i}: {out[i]} vs {expected}"

    return out, seed_hex


def statistical_diagnostics(bits: np.ndarray) -> dict[str, float]:
    """Compute statistical randomness tests on a bit array."""
    b = np.asarray(bits, dtype=np.int64).ravel()
    n = b.size
    if n == 0:
        return {}
    ones = int(b.sum())
    p1 = ones / n
    bias = p1 - 0.5
    # Monobit z-score and two-sided p-value via erfc
    z_mono = (2 * ones - n) / math.sqrt(n)
    p_mono = math.erfc(abs(z_mono) / math.sqrt(2.0))
    # Shannon entropy per bit
    h_shannon = 0.0
    if 0.0 < p1 < 1.0:
        h_shannon = -(p1 * math.log2(p1) + (1 - p1) * math.log2(1 - p1))
    # Lag-1 autocorrelation of (+1, -1) sequence
    s = 1 - 2 * b
    ac1 = float(np.dot(s[:-1], s[1:]) / (n - 1)) if n > 1 else 0.0
    # Wald-Wolfowitz runs test
    runs = int(1 + np.sum(b[1:] != b[:-1]))
    n0 = n - ones
    if ones > 0 and n0 > 0:
        exp_runs = 1.0 + (2.0 * ones * n0) / n
        var_runs = (2.0 * ones * n0 * (2.0 * ones * n0 - n)) / (n * n * (n - 1))
        z_runs = (runs - exp_runs) / math.sqrt(var_runs) if var_runs > 0 else 0.0
        p_runs = math.erfc(abs(z_runs) / math.sqrt(2.0))
    else:
        exp_runs, p_runs = 1.0, 0.0
    # Byte chi-square uniformity (if >= 256 bits)
    byte_entropy = None
    if n >= 8:
        n_bytes = n // 8
        byte_vals = np.packbits(b[: n_bytes * 8].astype(np.uint8))
        counts = np.bincount(byte_vals, minlength=256)
        probs = counts[counts > 0] / n_bytes
        byte_entropy = float(-np.sum(probs * np.log2(probs)))

    return {
        "n_bits": int(n),
        "fraction_ones": round(p1, 6),
        "bias": round(bias, 6),
        "shannon_entropy_per_bit": round(h_shannon, 6),
        "monobit_z": round(z_mono, 4),
        "monobit_p_value": round(p_mono, 6),
        "lag1_autocorrelation": round(ac1, 6),
        "runs": runs,
        "expected_runs": round(exp_runs, 2),
        "runs_p_value": round(p_runs, 6),
        "byte_shannon_entropy_max8": round(byte_entropy, 4) if byte_entropy is not None else None,
        "sha256_preview": hashlib.sha256(np.packbits(b.astype(np.uint8)).tobytes()).hexdigest(),
    }


@dataclass
class RandomnessCertificate:
    chsh_observed: float
    chsh_lcb: float
    delta_confidence: float
    eps_extractor: float
    min_entropy_per_round: float
    raw_bits_count: int
    total_min_entropy_bits: float
    extracted_bits_count: int
    extracted_hex: str
    toeplitz_seed_sha256: str
    raw_stats: dict
    extracted_stats: dict
