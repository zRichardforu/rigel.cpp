# Low-VRAM optimization measurements (P2b)

All measurements use the existing Huihui Qwen IQ1_M file, SHA256 3d2cc8cd3027d32e29125b0fcfa679db6c728ffdc86f45bfbd4367d077152955. No weights were downloaded or converted. The device is physical 4 GiB Navi24; a 2048 MiB managed device cap is not physical 2 GiB validation. Host cap is 11264 MiB. No new inference algorithm or Rigel acceleration is claimed.

## Bounded selection

Initial settings: Vulkan1, CPU experts, miss share .95, context 2048, batch 512, ubatch 128, threads 4, FA on, no repack, mmap, no speculative decoding. Every cache candidate has two exploratory warm repetitions, separate from its first request. The peak includes actual Vulkan allocation requirements/alignment and active native scratch, graph, model, KV, recurrent and bank buffers for this workload. Host/file residency and driver internals remain separate observations.

A next cache requires previous peak plus requested cache growth plus 192 MiB safety reserve plus 64 MiB projection uncertainty to fit 2048 MiB. Stop occurred before 768 MiB; 896 MiB was not attempted. The decision was made before those allocations, not after native OOM. Static requested cache is passed unchanged to upstream, whose geometry determines the actual bank size.

| Trial | Warm decode median tokens/s | Managed device peak bytes | Reported actual cache MiB | Cache hit rate | Expert payload uploaded bytes | Reported CPU contributions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cache-256 | 14.33439356 | 1405150736 | 255.06 | 0.283595 | 3604643840 | 88468 |
| cache-384 | 15.12219495 | 1539679760 | 383.36 | 0.343710 | 3464953856 | 80992 |
| cache-512 | 15.48560949 | 1673405968 | 510.89 | 0.397702 | 3325149184 | 74120 |
| cache-640 | 16.43029432 | 1807934992 | 639.19 | 0.457502 | 3175137280 | 66501 |
| threads6 | 15.90815034 | 1807934992 | 639.19 | 0.457502 | 3175137280 | 66501 |
| share90 | 15.84293325 | 1807934992 | 639.19 | 0.488890 | 5328633856 | 59323 |
| share100 | 13.58100057 | 1807934992 | 639.19 | 0.121985 | 739737600 | 113935 |
| ub64 | 16.45901133 | 1800594448 | 639.19 | 0.457502 | 3175137280 | 66501 |

CPU contributions are upstream reported/planned expert counts, not measured kernel dispatch counts. Uploaded payload covers the upstream expert cache only, not all bus traffic. Actual cache MiB is the upstream rounded logical allocation report; the managed device peak is native backing requirements and must not be reconstructed by summing those rounded numbers.

640 MiB was the best observed safe cache in this bounded initial sweep. The one-variable short trials tested threads 6, miss share .90 and 1.0, and ubatch 64. The latter was selected for longer sessions, with a tiny exploratory advantage over ubatch 128 that is not statistically resolved. The candidate is therefore 640 MiB cache, four threads, miss share .95, ubatch 64 and FA on. Other initial settings stay unchanged. FA off was separately tested after the longer series; its late-session result does not establish an independent kernel effect or exclude it as competitive. No Cartesian sweep or global optimum is claimed.

## Selected sessions and overhead controls

Five warm repetitions per session; off/on/off/on alternate in fresh processes. Accounting-only, detailed logging and pristine upstream are separate sessions. No tests or compilation ran concurrently with any timing session. Model SHA, prompt SHA, context, placement, cache, sampling (temperature zero, fixed seed), generation length and input bytes are identical for the matched pairs. Available clock/power-mode/temperature sysfs readings are saved before and after each session in benchmark-commands.json. No clocks, governor, swap or global cache settings were changed. First requests are NOT storage-cold: OS cache state remains uncontrolled.

| Session | Warm n | Decode median | Min..max | MAD | Prefill median tokens/s | Client TTFT median ms |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| pair-off-0 | 5 | 16.01204307 | 15.97574..16.40688 | 0.02446 | 27.895851 | 624.20258 |
| pair-on-0 | 5 | 15.60302561 | 15.39976..16.27163 | 0.20327 | 26.677827 | 683.97923 |
| pair-off-1 | 5 | 12.99623621 | 12.85073..15.71817 | 0.14551 | 25.097527 | 719.36558 |
| pair-on-1 | 5 | 13.04819768 | 12.99295..13.40192 | 0.05525 | 25.429197 | 670.68665 |
| pair-counters | 5 | 13.06637730 | 12.97086..13.23202 | 0.09393 | 24.612469 | 698.12212 |
| pair-logging | 5 | 13.05707845 | 12.85240..13.17950 | 0.09597 | 24.993517 | 748.08670 |
| pristine | 5 | 13.05408554 | 12.99087..13.40866 | 0.05756 | 24.554000 | 745.55442 |
| fa-off | 2 | 13.21658895 | 13.13485..13.29833 | 0.08174 | 23.380294 | 809.00205 |

Between-session drift is larger than the observed paired mode differences. Do not assign causal ledger overhead or claim a speedup from this series. The initial 16.45901133 tokens/s pilot and later roughly 13 tokens/s sessions demonstrate this limitation. Matching pristine's static configuration is the relevant control; the earlier 22.5891 upstream baseline is not a Rigel gain. Clocks/power/thermal/background variation and cache conditions require further control to establish a performance regression bound. The selected configuration is the best observed bounded candidate, not a proven universal optimum.

Detailed event logging was absent in pair-on-0 (zero rigel_budget action lines) while enforcement remained active, and present in pair-logging (74 event lines). Both retained final summaries, identical managed peak and zero outstanding reservations. Accounting-only off mode tracked the same peak with an unlimited logical pool, independently of enforcement. The host retained the known 68792320-byte staging cache at ordinary server termination; MEMORY_LIFECYCLE.md establishes how actual quiescent destruction releases it.

## Memory and first-request observations

| Session | First decode tokens/s | Peak RSS/HWM bytes | Min MemAvailable bytes | Process swap max bytes | Minor / major faults delta | Physical read bytes delta | Managed device peak bytes | Driver local heap max bytes |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| cache-256 | 14.011786 | 8441982976 | 11427983360 | 0 | 189413 / 70 | 1798144 | 1405150736 | 1407049728 |
| cache-384 | 14.466899 | 8442032128 | 11355762688 | 0 | 189417 / 39 | 0 | 1539679760 | 1541578752 |
| cache-512 | 15.075938 | 8442015744 | 11336388608 | 0 | 189427 / 62 | 135168 | 1673405968 | 1675304960 |
| cache-640 | 15.318138 | 8442011648 | 11326988288 | 0 | 189423 / 52 | 0 | 1807934992 | 1809833984 |
| threads6 | 15.181119 | 8442281984 | 11245129728 | 0 | 189567 / 101 | 0 | 1807934992 | 1809833984 |
| share90 | 15.286418 | 8442007552 | 11225673728 | 0 | 189439 / 56 | 0 | 1807934992 | 1809833984 |
| share100 | 13.164780 | 8442187776 | 11210002432 | 0 | 189401 / 63 | 0 | 1807934992 | 1809833984 |
| ub64 | 15.423036 | 8442089472 | 11092340736 | 0 | 189433 / 72 | 4096 | 1800594448 | 1802493952 |
| pair-off-0 | 14.219476 | 8698396672 | 10631069696 | 0 | 271366 / 55 | 0 | null | 1802493952 |
| pair-on-0 | 14.908805 | 8698441728 | 10609127424 | 0 | 271038 / 64 | 0 | 1800594448 | 1802493952 |
| pair-off-1 | 15.353483 | 8698454016 | 10618896384 | 0 | 271367 / 61 | 143360 | null | 1802493952 |
| pair-on-1 | 12.513138 | 8698335232 | 10611605504 | 0 | 271383 / 65 | 143360 | 1800594448 | 1802493952 |
| pair-counters | 12.466906 | 8698322944 | 10633797632 | 0 | 271360 / 48 | 0 | 1800594448 | 1802493952 |
| pair-logging | 12.447733 | 8698400768 | 10913349632 | 0 | 271349 / 67 | 0 | 1800594448 | 1802493952 |
| pristine | 12.664123 | 8696659968 | 11016024064 | 0 | 271043 / 98 | 26009600 | null | null |
| fa-off | 12.491490 | 8441991168 | 11379834880 | 0 | 189738 / 73 | 692224 | 1801364256 | 1803264000 |

RSS, HWM and each other field are independently sampled maxima; do not sum them or infer simultaneity. Driver observations overlap managed allocations and exclude no hidden physical users by guarantee. Pristine has no Rigel native event hook, so those observations are null. No watchdog triggered. Raw first/warm samples, native observations, allocation counts, cache statistics and exact commands are retained per session under build-rigel-results/p2b. results.json includes all samples and final pool snapshots.

## Automatic startup and planner connection

startup-identity.json freezes the local model/executable/shared-library hashes, memory-relevant settings, prompt identity, backend/loader environment and launch arguments. startup-calibration.json contains the four measured initial cache candidates. scripts/rigel/startup.py selects the fastest measured candidate fitting the explicit cap/reserve; it refuses unknown/non-finite peaks, identity mismatch, unverified overrides or insufficient space. --cache-mib stays authoritative even with --auto-cache. Unknown configuration changes require recalibration, not inferred compatibility.

The existing rigel-inspect planner was also run with a conservative 1152 MiB device mandatory envelope (resident model/KV/recurrent bytes plus a graph/scratch/padding remainder), and explicit 128 MiB host metadata / 128 MiB staging estimates. These are caller estimates, not measured category ownership. The existing discrete-2gb profile adds its 512 MiB reserve, producing a 384 MiB cache upper bound. Without this optional stricter plan the measured selector picks 640 MiB; with it the selector picks 384 MiB. No profile or reserve is silently loosened.

An actual selector launch used exec to preserve the monitored PID, passed checksum/environment checks, selected 640 MiB and generated eight tokens under the 2048 MiB ledger. This is a startup smoke test, not a new speed measurement. It does not extrapolate to unmeasured shapes, other hardware or full physical memory. The actual ledger rejects future allocations if estimates are insufficient.

```sh
python scripts/rigel/startup.py --measurement build-rigel-results/p2b/startup-calibration.json --identity build-rigel-results/p2b/startup-identity.json --device-mib 2048 --reserve-mib 192 --auto-cache
# Add --plan build-rigel-results/p2b/startup-plan.json for the stricter existing planner bound.
# Explicit --cache-mib 1024 returns 1024; it is not silently reduced.
GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_VULKAN1_MIB=2048 python scripts/rigel/startup.py --measurement build-rigel-results/p2b/startup-calibration.json --identity build-rigel-results/p2b/startup-identity.json --device-mib 2048 --reserve-mib 192 --auto-cache --executable build-vulkan/bin/llama-server
```

The last command intentionally starts a server with the calibrated arguments; use the existing watchdog for supervised operation. Per-session benchmark-commands.json records exact server harness commands, environments and hardware readings. Physical 2 GiB validation, complete host coverage and performance attribution remain separate gates.
