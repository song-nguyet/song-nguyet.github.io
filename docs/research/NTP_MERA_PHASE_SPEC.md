# NTP §5 payload and phase quantization — normative appendix

**Status:** normative clarification for the NTP frame v0.1–v0.4 test vectors. It documents the
deterministic transformation from a 64-D raw thought to the four `f32` MERA payload values,
`phase_q`, `norm_q`, and `phase_commit`. It does not change any wire format or measured claim.

## 1. Input padding and finite check

Given `thought`, build a length-64 float64 vector:

```text
v[i] = float(thought[i]) if i < len(thought) else 0.0    # i = 0..63
```

Only coordinates 0..63 are read. All of them must be finite before packing
(`NaN`/`±Inf` rejected). The test-vector input is `v[i] = cos(0.23 * i)` for `i = 0..63`.

## 2. SSPJ sanitization (`r_cut = 32`, `sigma_perp = 0.02`, seed `20261216`)

Coordinates `0..31` are unchanged. Coordinates `32..63` are replaced sequentially by
`0.02 * g()`, drawing Gaussian values from SplitMix64 + Box–Muller:

```text
state = 20261216
next_u64():
    state = (state + 0x9E3779B97F4A7C15) mod 2^64
    z = state
    z = ((z xor (z >> 30)) * 0xBF58476D1CE4E5B9) mod 2^64
    z = ((z xor (z >> 27)) * 0x94D049BB133111EB) mod 2^64
    return z xor (z >> 31)

next_f64():  return float(next_u64() >> 11) * (1 / 2^53)

g():
    u1 = max(next_f64(), 1e-15)
    u2 = next_f64()
    return sqrt(-2 * ln(u1)) * cos(2 * pi * u2)
```

For `i = 32..63`, assign `sanitized[i] = 0.02 * g()` in order.

## 3. MERA 16× compression (`64 -> 4`)

Start with `cur = sanitized`, `n = 64`, `theta = 0.42`, `c = cos(theta)`, `s = sin(theta)`,
`inv_sqrt2 = 1 / sqrt(2)`. Repeat four levels:

1. Periodic Givens rotation on each adjacent pair `(i, (i+1) mod n)` for
   `i = 0, 2, ..., n-2`, starting from `cur`:
   ```text
   dis[i]     = c * cur[i] - s * cur[j]
   dis[j]     = s * cur[i] + c * cur[j]
   ```
2. Periodic Haar on each pair `(i, i+1)`:
   ```text
   coarse[k] = (dis[2k] + dis[2k+1]) * inv_sqrt2
   detail[k] = (dis[2k] - dis[2k+1]) * inv_sqrt2
   ```
3. Set `cur = coarse`, `n = n / 2` (keep `detail` only for reconstruction).

After four levels `cur` has length 4: the MERA bulk IR written as four little-endian `f32`
payload values.

For the NTP test-vector input above, the payload bytes are:

```text
8135983fd95dbbbe193cfe3bccccf93a
= [1.1891328, -0.36595038, 0.007758629, 0.0019058227]
```

## 4. Phase/norm quantization (computed on `sanitized`, not on the 4-float payload)

With `tau = 2*pi`:

```text
re = sum_{k=0..63} sanitized[k] * cos(k * tau / 64)
im = sum_{k=0..63} sanitized[k] * sin(k * tau / 64)

phase_q = int((atan2(im, re) + pi) * 1_000_000) mod 2^64
norm_q  = int(sqrt(sum_k sanitized[k]^2) * 1_000_000) mod 2^64
```

For the test-vector input: `phase_q = 0x00000000000AB1D7`, `norm_q = 0x00000000003F7299`.

## 5. `phase_commit` by wire version

- **v0.1 (`NTP2`, wire version `0x02`):** let `mix = (session_key xor 0x517CC1B727220A95) mod 2^64`;
  `zk_phase_tag = keyed_mac64(le64(phase_q), mix xor norm_q)` using the custom 64-bit tag
  from `NTP.md` §6.
- **v0.2/v0.3/v0.4:** `phase_commit = u64_le(HMAC-SHA-256(commit_key, le64(phase_q) || le64(norm_q))[0..8])`.
  - v0.2: `commit_key` is the raw 32-byte key.
  - v0.3/v0.4: `commit_key` is the HKDF-SHA-256 domain-separated key from the corresponding spec.

For the v0.3 test vector (`commit_key = 5e2b29f8...208342df6`):
`phase_commit = 0x3454a18adbdb8be0`.

## 6. Reference verification

`bench/test_ntp_mera_spec.py` implements this appendix with Python's standard library only and
checks the payload bytes, `phase_q`, `norm_q`, and v0.3 `phase_commit` against the published
vectors. This is an internal specification check, not an external independent reproduction.
