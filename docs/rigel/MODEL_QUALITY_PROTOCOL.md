# Model quality protocol (P1c)

Status: protocol and diagnostic metrics implemented; full-model acceptance is unresolved. This protocol was written after the initial isolated P1c operation calibration and before fresh P1c model captures or any candidate corpus evaluation. Historical P1b logits are exploratory data, not a held-out acceptance set. No numerical budget is chosen to make the scaled Gemma candidate pass.

## Gates registered before candidate evaluation

1. Prototype-off Rigel must preserve matched pristine results, including exact tokenization, configuration, library provenance and callback policy. NaNs, invalid IDs, missing contributions and identity/lifetime failures are defects, regardless of statistical quality.
2. An isolated cache replay and an uncached resident replay using the same backend, packed bytes, F32 activations, scales and fixed diagnostic expert IDs must agree within the independently calibrated arithmetic envelope for that operation. Cache remapping must add no unexplained error. A CPU/GPU comparison does not isolate cache overhead.
3. Model acceptance requires a separately held-out corpus, enough independent passages for uncertainty estimation, and a predeclared loss/quality budget justified by the product's task requirements or an accepted native-backend control. Those inputs and the native envelope are not yet established. Consequently this phase cannot certify the full-model candidate. Individual GGML operation tolerances do not define a full-model loss budget.
4. Evaluate paired candidate-minus-control NLL with passage-level bootstrap confidence intervals (fixed seed, at least 10,000 resamples). The upper bound must fit the independently justified budget. Also inspect adverse passage tails, routing and probability changes; a passing aggregate must not excuse a systematic defect. Register corpus hash, split, bootstrap method and budget before scoring candidate output. Do not select or exclude passages after seeing results.

## Reproduction and comparability

Use scripts/rigel/numerical.py and its bounded teacher-forced native driver. Record model SHA256, executable and linked-library hashes, token sequence, initial empty KV state, context, batch/ubatch, repack, Flash Attention, threads, fusion, placement, cache share and all backend environment overrides. Reset state per passage. Run callback-free and instrumented matrices separately. Use the existing A/B/C/D/E/F and CPU diagnostics; CPU is a calibrated reference backend, not an assumption of mathematical perfection.

Use locally available, licensed evaluation data or operator-authorized data. Freeze normalized UTF-8 bytes and SHA256, preserve paragraph boundaries, and use the exact same tokens for each placement. Score every next token after a fixed prefix, excluding the last position without a target. The current debug driver caps sequences at 256 tokens; split long passages deterministically and report excluded prefixes rather than silently truncating. Aggregate NLL sums divided by scored-token counts, not means of passage perplexities. Distinguish teacher-forced prefill from one-step decode with identical histories. A short existing prompt is a regression smoke check only.

## Metrics

numerical.py implements float64 max-shifted log-softmax; per-position next-token NLL, per-passage mean NLL/perplexity; reference-to-candidate KL; reference top-10 probability mass, candidate mass on that same token set and sum of minimum probabilities on the reference set; argmax, ordered/set top-10 agreement; and absolute-logit p50/p90/p99/max plus relative squared L2. Overflowing perplexity remains null while NLL remains available. Aggregate across reports using scored-token weights. KL's direction and top-k set must stay explicit. Pure logit offsets have no effect on probabilities.

For instrumented runs, compare canonical selected-expert sets once per layer/token; do not count view aliases. Record router kth-minus-(k+1)th margins, original IDs, whether each selection matches its own router logits, and upstream divergence. A near-zero margin explains sensitivity but does not prove acceptable model quality. Targeted intermediate capture can change scheduling; observer runs cannot certify callback-free equivalence.

## Remaining work

A fixed, sufficiently broad held-out evaluation corpus, domain quality requirements, baseline native variation distribution, router-margin aggregation and passage bootstrap implementation remain outstanding. New metrics are tested analytically and may be applied to historical captures as diagnostics. No fresh scaled-candidate corpus score or throughput claim is authorized by this protocol alone. Fixed expert IDs are limited to isolated operation replay, never production routing.
