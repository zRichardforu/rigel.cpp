# Rigel.cpp — технический паспорт проекта

**Редакция:** 0.1 · 29.11.2026  
**Статус:** проектная спецификация, не описание готовой реализации  
**Рабочее название:** Rigel.cpp  
**Тип:** открытый форк llama.cpp / GGML  
**Девиз:** Run larger models, not larger hardware.

## 1. Назначение

Rigel.cpp — локальный кроссплатформенный inference runtime для dense и Mixture-of-Experts (MoE) моделей, оптимизированный для систем с ограниченной физической памятью. Основное отличие — аппаратно-адаптивное размещение тензоров и отдельных экспертов, ограниченные кеши, контролируемая подгрузка с NVMe и сохранение совместимости со стандартным GGUF без обязательных фирменных весов.

Основной пользователь: владелец бюджетного ПК, ноутбука, старой GPU либо Apple Silicon, которому необходимо запускать модели, не помещающиеся в видеопамять. Полностью локальная работа без обязательной регистрации, облака или скачивания дополнительных компонентов во время inference.

## 2. Исходная база и отличие от референса

- Форк актуальной стабильной/проверенной ревизии ggml-org/llama.cpp; зафиксировать SHA в docs/UPSTREAM.md. Сохранить публичный API llama, исходные команды и возможность отключить расширения Rigel.
- Upstream уже содержит MoE GPU cache (`--moe-cache-mib`), CPU-обработку части промахов (`--moe-cache-cpu-share`) и `scripts/moe-cache-tune.py`. Не дублировать это. Изучить существующие буферные типы, scheduler и графы архитектур.
- Betelgeuse — исследовательский референс для bounded expert residency и out-of-core paging. Изучать исторические реализации отдельно от v0.7.0. Исторический результат DeepSeek 18.92 tok/s получен в тёплом сценарии с DSpark speculative decoding, поэтому не является честным прямым baseline для Rigel.
- Новая ценность Rigel: проверяемый memory envelope для 2–4 GiB VRAM, переносимость paging, единая модель памяти UMA/discrete, универсальный загрузчик сторонних GGUF и hardware-aware планирование. Сравнение с актуальным upstream обязательно: новизна и ускорение не предполагаются заранее.

## 3. Целевые платформы и модели

| Платформа | Оборудование | Цель |
|---|---|---|
| Основная | RX 6550M, 4 GiB VRAM, 16 GiB RAM, NVMe, Linux x86-64 | Qwen3.6-35B-A3B IQ1_M; Vulkan, >1 tok/s |
| Минимальная dGPU | 2 GiB VRAM, 8–16 GiB RAM | Малые MoE; 35B с 16 GiB RAM — исследовательская цель |
| Apple Silicon | M-series, 8/16/24/32+ GiB общей памяти | Metal, GGUF, UMA-aware; 35B IQ1/IQ2 на 16 GiB — цель |
| APU / iGPU | AMD/Intel, 8–64 GiB shared memory | Vulkan и CPU; учитывать общую физическую память |
| NVIDIA | 4–16+ GiB VRAM | CUDA, переносимые механизмы кеша |
| AMD ROCm | Совместимые с установленным HIP GPU | HIP; неподдерживаемые устройства — Vulkan/CPU |
| CPU-only | x86-64 / ARM64 | Обязательный контрольный путь и fallback |
| Frontier эксперимент | 12–16 GiB VRAM + 16–32 GiB RAM + достаточный NVMe | DeepSeek V4.1 Flash и аналоги, только при наличии реализованной архитектуры |

ОС: Linux первым, macOS ARM64 и Windows x86-64 как полноценные цели. Поддержка конкретного GPU/драйвера/квантизации устанавливается тестами, не названием в таблице.

Эталон: Qwen3.6-35B-A3B, ~3B активных параметров, сторонний IQ1_M GGUF (например bartowski, заявленный размер 9.42 GB). IQ1 имеет существенные потери качества; IQ2/смешанные варианты — практическая цель. Мультимодальность, специфические новые архитектуры и draft-модели не входят в MVP, пока не проверены upstream. Dense-модели обязаны сохранять исходную функциональность.

## 4. Требования к производительности и приёмке

| Уровень | Критерий для основной конфигурации |
|---|---|
| MVP | Реальный запуск IQ1_M, контекст 2048, один запрос, 128 generated tokens без OOM, >1 tok/s median decode |
| Target | 3–5 tok/s на том же сценарии, если профиль измерений подтверждает достижимость |
| Stretch | 8–10+ tok/s; не обещание, а гипотеза |
| Regression | При выключенном Rigel не должно быть значимой деградации upstream; первоначальный порог 5% с учётом шума |
| Optimization | Цель +15% decode к лучшему настроенному upstream при том же envelope и качестве либо снижение peak memory при сопоставимой скорости |

Все числа — цели, не результаты. Для 2 GiB и Apple 8 GiB не обещается запуск 35B; возможность определяется полной памятью, файлами модели, контекстом, рабочими буферами и ОС. DeepSeek Flash на 16 GiB VRAM — отдельный этап R&D, не требование первой версии. Никаких гарантий сопоставимости с Betelgeuse до измерения одинаковой нагрузки и алгоритма.

## 5. Архитектура

```mermaid
flowchart TD
  A[CLI / llama-server / Web UI] --> B[Upstream model and context]
  B --> C[GGUF tensor and expert index]
  B --> D[MoE graph integration]
  C --> E[Memory planner and residency manager]
  D --> F[Adaptive expert scheduler]
  E <--> F
  F --> G[GGML compute and transfer]
  E --> H[Bounded disk reader]
  G --> I[CPU / Vulkan / CUDA / HIP / Metal]
  H --> E
  J[Quantization tools] --> C
  E --> K[Telemetry]
  F --> K
```

### 5.1 Memory topology

Не отождествлять backend и тип памяти. LPDDR — физическая память; Metal — вычислительный backend. Общие структуры: `MemoryTopology {discrete, unified, hybrid, host_only}`, `MemoryDomain {device_local, host, host_pinned, unified, file_mapped}`, `MemoryBudget`, `BackendCapabilities`. Имена условны; сначала изучить аналогичные upstream API.

- Discrete: VRAM → RAM → NVMe; bounded GPU/host cache, staging, резерв обязательных тензоров.
- Unified: единый физический бюджет CPU/GPU, не суммировать RAM и VRAM; zero-copy только там, где допустимо; не дублировать mapped/shared buffers без причины. Для Metal учитывать `hasUnifiedMemory`, `recommendedMaxWorkingSetSize`, `currentAllocatedSize`, давление памяти ОС. Рекомендованный working set — не абсолютная гарантия.
- Vulkan: запросить memory heaps/types, при наличии VK_EXT_memory_budget использовать heap budgets/usage; учитывать shared heaps и ограничение max allocation. При отсутствии расширения — консервативная оценка.
- CUDA/HIP: использовать доступные native/ggml device memory query. Не считать, что все GPU поддерживают все форматы.
- RAM budget учитывает anonymous RSS, резидентность file mappings, pinned buffers, OS reserve и page cache без двойного подсчёта; учитывать cgroup limits где доступны. На UMA отдельно учитывать logical allocations, физическая память считается один раз.
- Планировщик: сначала tokenizer/model metadata, dense weights, attention/recurrent state, KV, compute graph/workspace, staging и reserve; потом expert cache. Проверка целочисленного переполнения, alignment, аллокаций. Контекст/батч/placement не меняются скрытно, если пользователь задал их явно. При невозможности — объяснимый отказ и рекомендации.
- Профиль 4 GiB: стартовый резерв GPU 512 MiB, пользовательский бюджет 3584 MiB либо меньше по фактической доступности; RAM 11–12 GiB process envelope как предварительный профиль. Значения не считаются универсальными. Никаких глобальных изменений swap, sysctl, memory locking без явного согласия.

### 5.2 Expert metadata, cache and lifecycle

Ключ эксперта: идентификатор модели, слой, expert ID, tensor role, quant type/representation; один эксперт может включать gate/up/down и другие тензоры. Дескриптор: shard, offset, length, shape, strides, block size, alignment. Индексация через фактические GGUF метаданные и архитектурно-специфические views, не через регулярки по имени модели. Проверять границы файлов, блоки квантизации и переполнения. Не предполагать однородный тип всех тензоров.

- Переиспользовать upstream MoE cache и его trace/replay инструменты. Новая политика — только при наличии выигрыша.
- Состояния `absent -> loading -> resident -> in_use -> evictable` плюс failure/cancel; single-flight load, bounded queues, refcount/fences, RAII. Никогда не вытеснять данные до завершения GPU/CPU работы.
- Базовый LRU/существующая upstream политика; альтернативы frequency/recency/cost-aware; сравнить по trace и real inference. Score: P(reuse) × time_saved / bytes, учитывая latency и traffic.
- Shared experts и dense weights отличаются от routed experts. Не менять top-k, gating, normalization, expert ids, веса или порядок необходимых операций ради скорости. Не скрывать approximate режимы.

### 5.3 Adaptive dispatch

Выбор CPU/GPU для уже выбранных роутером экспертов по оценке end-to-end стоимости: GPU = transfer + compute + queue + sync; CPU = compute + queue + activation/result transfer. Учесть backend kernels, batch size, quant, RAM/PCIe bandwidth, overlap и current residency. Замеры microbench + EWMA; hysteresis и bounded exploration. Сначала использовать upstream fixed cpu-share, затем адаптацию только после профилирования. Для UMA избегать бессмысленного копирования; учитывать contention CPU/GPU общей памяти.

GPU cache hits не гарантируют лучший вариант при большом batch; prefill и decode имеют отдельные планы, но один согласованный lifecycle. Обязательные эксперты всегда выполняются. Fallback на CPU возможен только если операция реализована и корректна. Иначе явная ошибка до исполнения.

### 5.4 Out-of-core storage

- Сначала mmap/pread, затем опциональный async I/O: io_uring при наличии, portable worker pool, Windows overlapped I/O, macOS pread/portable worker pool. Direct I/O не универсален, не обязателен; учитывать alignment, EOF и fallbacks.
- Чтение только нужных ranges, coalescing, staging/double-buffering, bounded queue depth; лимиты кешей RAM и pinned memory. Избегать duplicate full model copy и чтения полного тензора ради отдельного expert slice.
- Prefetch после известного routing сначала; speculative prefetch следующих слоёв опционально с confidence/budget/cancel. Промах предсказания не меняет routing или результат.
- Проверять I/O errors, short reads, cancellation, checksum/manifest; не изменять исходный GGUF. Измерять cold/warm runs отдельно, логировать физический I/O и page faults где возможно. Не очищать глобальный OS cache без явного разрешения.
- Когда обычный upstream loader требует полной резидентности/аллокации, необходим настоящий lazy allocation/paging hook, а не только mmap-флаг. Реализация зависит от архитектуры.

## 6. GGUF и сторонние модели

P0: запуск любого корректного GGUF, архитектура и типы тензоров которого поддержаны выбранным upstream и доступными backend/fallback. Никаких allowlist по имени автора, repository или модели. Official/community (bartowski, Unsloth и другие), merged, fine-tuned, distilled, abliterated/uncensored, split GGUF; LoRA — существующий upstream путь. Аблитерация не требует отдельного runtime, если структура модели не изменена. Не ограничивать загрузку фирменными weights, но проверять структуру и лицензии.

Опциональный `.ridx` sidecar: version, model/shard identity (hash), tensor ranges, expert layout, alignment, feature flags, checksum. При отсутствии или несовпадении — безопасно перестроить либо использовать исходный путь. Не доверять offsets sidecar без проверки; не кешировать пользовательский текст по умолчанию. Оригинальный GGUF read-only и совместим с upstream.

`rigel-inspect` показывает архитектуру, tensor types, размеры, shards, expert layout, backend capabilities, план памяти, причину несовместимости. В MVP возможен режим inspect существующего executable вместо отдельного бинарника.

## 7. Mixed quantization

| Режим | Приоритет | Реализация |
|---|---|---|
| Native mixed | P0 | Исполнять готовый GGUF с разными типами тензоров; сохранять исходную точность и layout |
| Static mixed | P2 | Использовать upstream llama-quantize, imatrix и --tensor-type; планирование по памяти, sensitivity и поддержке kernels |
| Per-expert mixed | P3 | Отдельный формат/layout или versioned sidecar, когда packed expert tensor не позволяет неодинаковые ggml types; не выдавать такой bundle за стандартный GGUF |
| Dynamic mixed | P3 | Выбор заранее подготовленных representations из одного high-precision checkpoint; по умолчанию выключен, фиксировать policy/изменения качества |

Форматы: существующие upstream IQ1/IQ2/IQ3/IQ4, K-quants, Q4/Q5/Q8, FP16/BF16/F32 и другие по feature detection. Нельзя считать nominal bits точным размером; использовать фактический block size и metadata overhead. Проверять `supports_op`, buffer type и конкретные kernels. Не распаковывать всю модель в FP16 для обхода ограничений. Разрешён ограниченный временный conversion, если включён явно и помещается в budget.

Экспериментальная static policy: router/norm — исходная/высокая точность; sensitive attention/recurrent, embeddings/head, shared experts — Q4–Q8 или исходная по чувствительности; routed experts — IQ1/IQ2/IQ3. Не снижать точность автоматически на основании только частоты активации. Целевой размер — ограничение оптимизации с quality metrics (perplexity, logits, небольшой task suite). Не переквантизировать low-bit веса в более высокий тип как способ восстановления информации. Quant tools независимы от Runtime; никаких обязательных дополнительных файлов для обычного GGUF.

## 8. Пользовательские интерфейсы

CLI и сервер расширяют upstream, не создают второй HTTP/runtime stack. Предложенные флаги (контракт проекта; согласовать с текущими аргументами upstream):

```bash
rigel-cli -m model.gguf --rigel-profile discrete-4gb -c 2048
rigel-server -m model.gguf --rigel-profile apple-16gb --host 127.0.0.1 --port 8080
rigel-inspect model.gguf --json
```

Новые namespaced options только если отсутствует аналог: `--rigel-profile`, `--rigel-vram-mib`, `--rigel-host-mib`, `--rigel-unified-mib`, `--rigel-paging`, `--rigel-policy`, `--rigel-strict-memory`; переиспользовать существующие -c, -b, -ub, -ngl, -cmoe, --moe-cache-mib и --moe-cache-cpu-share в проверенной ревизии. Вывести effective config, warnings и источник каждого значения. Default: Rigel off или явно выбранный профиль; без неожиданных изменений legacy поведения.

OpenAI-compatible REST: сохранить upstream `/v1/chat/completions`, `/v1/completions`, `/v1/models`, SSE streaming, ошибки и отмену. `/health` по upstream. Namespaced read-only endpoints `/rigel/v1/hardware`, `/rigel/v1/memory`, `/rigel/v1/metrics` после MVP. Версионировать схему и единицы. Не публиковать пути/тексты без opt-in. Server localhost default, переиспользовать auth upstream; не открывать arbitrary filesystem browser или unauthenticated admin API.

Web UI: встроенный upstream интерфейс, дополненный GPU/backend info, токенами/с, RAM/VRAM либо UMA, cache hits, CPU share, transfer bytes, paging, warnings. Не добавлять Electron, Python web server или тяжёлый отдельный frontend. Одна модель/один inference slot в low-memory profile по умолчанию, явно разрешаемая concurrency позже. Не делать web search/RAG частью P0; OpenAI API позволяет интегрировать внешние клиенты.

## 9. Структура репозитория (предлагаемая, не обязательная копия дерева)

```text
llama.cpp fork/
  ggml/                      # upstream; минимальные backend hooks
  src/
    llama-moe-cache.*         # существующий код, не дублировать
    rigel/
      memory/                # topology, budget, residency
      moe/                   # index, policy, dispatch, paging integration
      storage/               # bounded readers, async I/O
      quant/                 # runtime quant compatibility; later planner
      telemetry/             # counters, timings, structured metrics
  common/                    # integrate upstream args and profiles
  tools/
    cli/ server/ quantize/   # reuse upstream
    rigel-inspect/           # optional, or existing tool mode
  profiles/                  # hardware and quant profiles, versioned
  tests/                     # follow upstream conventions
  scripts/rigel/             # baseline, comparison, trace, reporting
  docs/rigel/                # architecture, upstream, hardware, bench, roadmap
  AGENTS.md
  LICENSE / AUTHORS          # upstream and third-party notices
```

Do not create empty modules just to match this tree. Use current upstream language standard and CMake conventions; no unnecessary dependencies or custom hardware abstraction duplicating GGML. C++ RAII; thread-safety, bounded memory, error handling. Python only for tooling/tests where already supported. Apple platform code Objective-C++ where required. No forced C++20 migration.

## 10. Verification and benchmarking

- Baselines at pinned SHA: CPU-only; tuned upstream with CPU experts and no cache; tuned upstream with cache and CPU-share; Rigel with extensions. Same model SHA, seed, prompt, context, batch, sampler, GPU driver, threads, power profile. Avoid cherry-picking.
- Decode `tg128` or forced 128 tokens; prefill `pp128/512/2048`; TTFT; 3–5 repeats; median and p95 where meaningful. Include cold and warm runs with explicit definition; record early EOS separately, no fabricated output lengths. Fixed prompt(s), separate correctness cases, no speculative decoding for primary test.
- Measure peak resident host bytes, physical/shared memory accounting, peak device allocation, cache bytes/hits/misses, upload/download bytes, disk physical reads, faults, load time and sustained generation. Specify unavailable metrics as null, not zero. Capture machine/OS/driver/commit/model hash and exact CLI in JSON/CSV; raw logs retained without prompts by default.
- Test deterministic CPU reference logits and top-k, backend-specific tolerances documented; greedy agreement for short stable test fixtures, no bitwise equality across arbitrary backends. Validate expert selection and contributions against reference, handle near-ties. Compare quality (PPL/tasks) when weights change. No new quantization hidden in performance runs.
- Unit tests: budget overflow, offsets/strides/block layouts, malformed/sharded GGUF, cache eviction pinned/in-flight, cancellation/short read, topology/UMA no double-count, feature fallback, argument precedence.
- Integration: tiny supported dense and MoE GGUF fixture, CPU CI; actual hardware tests optional but reported separately; Linux Vulkan, CUDA/HIP where supported, macOS Metal, Windows build. Test OOM/fail gracefully, SSE, server cancellation, legacy commands, cache off. No large weights in repo; fixture licences and hash documented. CPU CI must not pretend to certify GPU behavior.

## 11. Roadmap and gates

| Phase | Deliverable | Gate |
|---|---|---|
| P0a | Upstream audit, pinned baseline, repo plan, benchmark harness | CPU build/tests, baseline commands reproducible, gaps documented |
| P0b | Memory topology, budgets, hardware probes, profiles, dry-run inspect | Unit tests, existing CLI/server unaffected; truthful capability report |
| P0c | Reuse existing MoE cache with low-memory planning + Vulkan target | Actual RX 6550M Qwen IQ1 >1 t/s test or explicitly unmet hardware gate |
| P1 | Adaptive dispatch, bounded cache policies, prefill/decode plans | Improvement vs tuned upstream or documented rejection of change |
| P1b | Apple UMA/Metal validation; CUDA/HIP/Windows portability | Measured backend compatibility, no UMA double-counting |
| P2 | NVMe lazy expert paging, controlled host/device cache; native mixed remains P0 | Run model exceeding memory on verified hardware with bounded resident footprint |
| P2b | Static mixed quant planner, quality testing, UI telemetry | Size/quality tradeoffs measured, standard GGUF preserved when possible |
| P3 | Per-expert/dynamic representations, frontier model research | Explicit experimental gates; no compatibility or speed claims without tests |

Prioritize core engine and measurement over branding/UI. Each phase independently buildable. If hardware unavailable, mark hardware gates NOT RUN, never replace real evidence with a mock.

## 12. Risks, limitations, licensing

- GPU with 2 GiB VRAM may not fit even mandatory weights/graph; CPU placement or rejection is valid. Low RAM may require storage paging and significantly lower throughput.
- SSD speed advertised sequentially is not random expert-read bandwidth. PCIe, RAM, CPU quant kernels, synchronization, routing locality, thermal limits can dominate. Prefetch may hurt performance. IQ1 quality and kernel support vary.
- M-series shared memory is finite and shared with OS; avoid swap thrashing. ROCm support for RX 6550M is not guaranteed, Vulkan is main target. Native Apple Metal preferred over Vulkan translation layers.
- New MoE architectures may require model-specific kernels and graph support. DeepSeek reference is research, not a promise that a GGUF alone suffices.
- Engine MIT consistent with upstream; preserve copyright/AUTHORS and third-party notices. Model weights have independent licences; do not redistribute without permission. Audit any borrowed implementation and provenance.
- No claims that this specification has been implemented or tested. No access to target GPU or current repository checkout was supplied in this task.

## 13. References (verify at pinned revision)

- llama.cpp: https://github.com/ggml-org/llama.cpp
- MoE cache: https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- Cache tuning: https://github.com/ggml-org/llama.cpp/blob/master/scripts/moe-cache-tune.py
- Build options: https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- Server: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Quantization: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- Betelgeuse, including historical benchmarks: https://github.com/Betelgeuse-AI/Betelgeuse
- Historical paging: https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/fluxaeros.md
- Apple Metal inspection: https://developer.apple.com/documentation/metal/device-inspection
- Example third-party quant: https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF
