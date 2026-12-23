# Note #6 — The Causal-Relay Trilogy (`C24–C26`): what actually crosses between two model families

*2026-12-23 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Earlier claims showed accuracy gains on tiny held-out splits, yet accuracy alone cannot answer a harder mechanistic question: **does the 30-layer `SmolLM2-135M` receiver genuinely read information out of the continuous vector sent by `Qwen2.5-0.5B`, or is it leaning on template priors?** And what happens when the sender stops sending static word embeddings and actually runs all 24 real transformer layers?

We ran three pre-registered five-seed studies (`C24–C26`, frozen SHA-256 splits, Holm-adjusted sign-flip *p*-values across four tests per study, 10,000 stratified bootstrap resamples, zero post-hoc threshold relaxing).

## 1. `CAUSAL-RELAY-01` (`C24`) — static embedding sender works causally, peaks at `L20–L24`

On `relay-causal-audit-v1` (48 held-out items across `opposite`, `past`, `capital`, `category`; 5 seeds `4101..4105`):

- **H1** symmetric slot swap: **`+4.6391 nats`** (`[+4.4292, +4.8489]`, 5/5, Holm *p* = `0.0002`) — **pass**.
- **H2** vs zero/Gaussian null: **`+5.2098 nats`** (`[+5.0257, +5.3939]`, 5/5, Holm *p* = `0.0002`) — **pass**.
- **H3** edge-level attention knockout (`q=T-1 → k=slot`): **`+4.1356 nats`** (ctrl `−0.1316`, diff `+4.2672`, 5/5, Holm *p* = `0.0002`) — **pass**.
- **H4** Layer-29 slot residual patching: **`+0.0447 nats`** — **fail** (missed pre-registered `0.05` threshold by `0.0053` nats because the information has already migrated into `h_final` by Layer 29).

On the 16-item circuit subset, `R_slot(l)` and `R_final(l)` trace a clean handoff crossing between `L19` and `L25`, while single-layer KO peaks at **`L20` (`+0.724`), `L22` (`+0.701`), `L23` (`+0.621`), `L24` (`+0.464`)**. Still, `gold` (`24.17% / 50.0%`) trails 95-byte UTF-8 text `B3` (`25.0% / 58.33%`), and `capital` barely moves under swaps (`+0.098 nats`).

![CAUSAL-RELAY-01](../assets/causal_relay_audit.png)

## 2. `CAUSAL-RELAY-02` (`C25`) — blind 24-layer contextual states collapse completely

Next we built a memory-safe BF16 layer-streaming extractor (`bench/qwen25_streaming.py`, exact Qwen2 Q/K/V biases, `rope_theta=1e6`, tied `lm_head`) and ran **all 24 real layers** of `Qwen/Qwen2.5-0.5B` (`88c14255...`) on `relay-contextual-audit-v2` (64 held-out items / 32 minimal pairs sharing the same final sender token `"."`).

- **Every contextual causal test failed:** **H1** `−0.0453 nats` (0/5 positive), **H2** vs `L0` `−0.0453` (`L0` exact `0.0000`), **H3** KO `−0.0269` (ctrl `−0.0007`). `L24` hit **`0.00% Top-1 / 0.94% Top-5`**; a 5-layer Procrustes sweep got **`0.0% / 0.0%`** everywhere; even though `B0` 0-hop text reached **`48.44% / 78.13%`**.
- **Why `H4` (`+1.1030 nats` vs `B3-Top1`) was a trap:** On `role_binding` (where base Qwen solved **16/16 = 100%**), `B3-Top1` **crushed `L24` by `+2.27 nats`** (`H4 = −2.2717`). On the other three families, the non-instruct base model emitted `"______"` / `"now"`, dragging `B3-Top1` down below a constant family prior. Without `H1–H3`, a naive log-prob margin benchmark would have celebrated a completely broken relay.
- **Root cause:** At `"."`, `L24` minimal pairs share **cosine `0.9781`** — 98% of the residual is a common punctuation/syntax vector, swamping the 2% contextual binding delta over only 192 unaligned background prompts.

![CAUSAL-RELAY-02](../assets/causal_relay_02.png)

## 3. `CAUSAL-RELAY-03` (`C26`) — answer-cue + centering + leak-free `W_lex` restores causal binding (partially)

Moving the extraction point to the answer-aligned `oracle_text` position, subtracting the train-only global mean `μ_tr`, and aligning via leak-free `W_lex` (3,957 matched BPE words disjoint from held-out) immediately lit up a monotonic zero-shot probe curve across Qwen depth: **`57.8%` (`L12`) → `62.5%` (`L18`) → `71.9%` (`L24`; `neg_polarity` `94%`, `role_binding` `81%`, `update_overwrite` `69%`)**.

Pre-registering `bench/run_causal_relay03.py` (`19248df`, seeds `6101..6105`) before training produced a sharp partial recovery:

- **H1** `Δ_sym(K1)`: **`+0.2320 nats`** (`[+0.1145, +0.3496]`, **5/5**, Holm *p* = **`0.0138`**) — **pass** (`+0.277 nats` reversal vs `C25`).
- **H2** `K1 − raw_L24`: **`+0.1894 nats`** (5/5, Holm *p* = `0.0567`) — **fail** (short of `0.20`).
- **H3** `drop_slot(K1)`: **`+0.1087 nats`** (5/5, specificity diff `+0.1020`, 5/5 pass, Holm *p* = **`0.05025`**) — **fail** (missed `0.05` by `0.00025`).
- **H4** `K2([L18,L24]) − K1([L24])`: **`+0.0141 nats`** (2/5, Holm *p* = `0.831`) — **fail**.
- **Per-family split (`K1` / `K2`):** **`neg_polarity` `+0.579 / +1.120 nats`**, **`role_binding` `+0.645 / +0.534`**, while `update_overwrite` (`−0.046 / −0.259`) and `context_anchor` (`−0.250 / −0.410`) stay negative. Top-1/Top-5 (`0.62% / 7.50%` `K1`, `1.56% / 10.94%` `K2`) remain far below `B0` (`48.44% / 78.13%`).

![CAUSAL-RELAY-03](../assets/causal_relay_03.png)

## What this teaches us

1. Continuous cross-family transfer **is causally real** when lexical/answer-cue geometry is aligned (`C24` `+4.64 nats`, `C26` `+0.232 nats`, `neg_polarity` `K2 +1.12 nats`).
2. Naive hidden-state transfer **breaks silently** on anisotropic punctuation-final residual states (`C25` `−0.045 nats`), and log-prob margins against weak base-model text baselines can look positive purely from prior artifacts.
3. On small models and short prompts, **explicit UTF-8 text still wins by a wide margin** on end-to-end accuracy (`B0` `48.4%` vs `K2` `1.6%`).

Full artifacts and rerun commands: [`CLAIMS.md`](../CLAIMS.md) (`C24–C26`) and [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
