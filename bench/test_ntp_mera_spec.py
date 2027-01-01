#!/usr/bin/env python3
"""Verify the NTP MERA/phase specification appendix against published vectors."""
from __future__ import annotations

import hashlib
import hmac
import math
import struct
import unittest

MASK64 = (1 << 64) - 1


class _SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64(self) -> float:
        return float(self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def gaussian(self) -> float:
        u1 = max(self.next_f64(), 1e-15)
        u2 = self.next_f64()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _sspj_sanitize(vec: list[float]) -> list[float]:
    rng = _SplitMix64(20261216)
    out = [float(x) for x in vec]
    for i in range(32, 64):
        out[i] = rng.gaussian() * 0.02
    return out


def _mera_compress(boundary: list[float]) -> list[float]:
    n = 64
    cur = [float(boundary[i]) for i in range(n)]
    theta = 0.42
    c, s = math.cos(theta), math.sin(theta)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(4):
        dis = list(cur)
        for i in range(0, n, 2):
            j = (i + 1) % n
            a, b = cur[i], cur[j]
            dis[i] = c * a - s * b
            dis[j] = s * a + c * b
        coarse = []
        for i in range(0, n, 2):
            coarse.append((dis[i] + dis[i + 1]) * inv_sqrt2)
        cur = coarse
        n //= 2
    return cur


def _phase_norm(sanitized: list[float]) -> tuple[int, int]:
    re_acc = sum(v * math.cos(2.0 * math.pi * k / 64.0) for k, v in enumerate(sanitized))
    im_acc = sum(v * math.sin(2.0 * math.pi * k / 64.0) for k, v in enumerate(sanitized))
    phase_q = int((math.atan2(im_acc, re_acc) + math.pi) * 1_000_000.0) & MASK64
    norm_q = int(math.sqrt(sum(v * v for v in sanitized)) * 1_000_000.0) & MASK64
    return phase_q, norm_q


def _keyed_mac64(data: bytes, key: int) -> int:
    key &= MASK64
    h = key ^ 0x9E3779B97F4A7C15 ^ ((len(data) * 0xBF58476D1CE4E5B9) & MASK64)
    for offset in range(0, len(data), 8):
        chunk = data[offset : offset + 8]
        word = 0
        for i, b in enumerate(chunk):
            word |= (b & 0xFF) << (i * 8)
        h ^= (word * 0x94D049BB133111EB) & MASK64
        h = (((h << 29) | (h >> (64 - 29))) + 0xD6E8FEB86659FD93) & MASK64
        h ^= h >> 31
    return h & MASK64


class TestNtpMeraPhaseSpec(unittest.TestCase):
    def test_vector_payload_and_phase_quantization(self) -> None:
        thought = [math.cos(0.23 * i) for i in range(64)]
        sanitized = _sspj_sanitize(thought)
        bulk = _mera_compress(sanitized)
        self.assertEqual(struct.pack("<4f", *bulk).hex(), "8135983fd95dbbbe193cfe3bccccf93a")
        phase_q, norm_q = _phase_norm(sanitized)
        self.assertEqual(phase_q, 0xAB1D7)
        self.assertEqual(norm_q, 0x3F7299)

    def test_v01_zk_phase_tag_matches_published_vector(self) -> None:
        thought = [math.cos(0.23 * i) for i in range(64)]
        phase_q, norm_q = _phase_norm(_sspj_sanitize(thought))
        session_key = 0x20261216CAFEBEEF
        mix = (session_key ^ 0x517CC1B727220A95) & MASK64
        tag = _keyed_mac64(struct.pack("<Q", phase_q), mix ^ norm_q)
        self.assertEqual(tag, 0x705220C43F0951B3)

    def test_v03_phase_commit_matches_published_vector(self) -> None:
        thought = [math.cos(0.23 * i) for i in range(64)]
        phase_q, norm_q = _phase_norm(_sspj_sanitize(thought))
        commit_key = bytes.fromhex("5e2b29f83531562236216a73dd2a9c208c1287bcb8e4692a44c38bc208342df6")
        digest = hmac.new(commit_key, struct.pack("<QQ", phase_q, norm_q), hashlib.sha256).digest()
        self.assertEqual(struct.unpack("<Q", digest[:8])[0], 0x3454A18ADBDB8BE0)


if __name__ == "__main__":
    unittest.main()
