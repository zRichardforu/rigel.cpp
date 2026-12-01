# P2a allocation coverage

The ledger is a managed-allocation limit, not a whole-process physical limit. Each owned Vulkan VkDeviceMemory allocation is charged from its memory requirements before vkAllocateMemory. Buffer views/suballocations share the existing vk_buffer owner. CPU backend buffers charge their malloc payload size. Malloc metadata, page rounding and residency are not inferred from that payload.

| Family | Ownership / integration | Coverage |
| --- | --- | --- |
| Model tensor copies | llama_model::load_tensors / ctxs_bufs -> backend buffers | Owned CPU and Vulkan buffers covered; from_ptr mapped aliases are excluded |
| Expert banks | llama_moe_cache impl bank contexts -> backend allocations | Same backing hook; no separate logical bank charge; existing destruction frees owners |
| KV cache / recurrent state | llama_memory_bufs and KV/recurrent implementations | Covered when allocated by CPU/Vulkan buffer hooks |
| Graph compute | ggml_gallocr/scheduler buffer owners | Covered backing buffers, not individual tensor views |
| Vulkan scratch / temporary dequantization | ggml_vk_create_buffer | Covered even when allocated outside generic GGML buffer API |
| Vulkan host staging | native host-visible VkDeviceMemory | Covered host pool; host-visible device-local memory on discrete GPU debits device pool |
| Vulkan owned portable aligned host allocations | ggml_vk_host_malloc host_allocations | Covered aligned payload; imported Vulkan views do not charge again |
| External/imported host buffers | import_ptr / from_ptr | Externally owned; no physical charge. Pinning/residency not enforced |
| Mapped GGUF weights | llama_mmap, model loader mapping owners | Virtual mapping and OS-resident pages observed by telemetry, not enforced |
| CPU repacked weights | specialized CPU_REPACK delegates to default CPU buffer | Backing covered through the existing charge; P2b corrects the earlier audit |
| CPU graph workspace / plan workspace | Owned CPU new[] work_data | Covered in P2b; non-buffer ggml_init context arenas remain outside coverage |
| CPU temporary dequantization | Kernel arrays and owned backend work_data | P2b covers backend/graph-plan work_data; other vectors/stack/context arenas remain outside accounting |
| Driver pipelines, descriptors, command pools | driver/native Vulkan | NOT covered by buffer VkDeviceMemory hook |
| Tokenizer, metadata, logits, STL/HTTP buffers | non-GGML heap | NOT covered |
| CUDA/HIP/Metal/RPC/other backends | separate allocators | NOT integrated or certified |

A native allocation gets one ledger identity, independent of telemetry logical-buffer IDs. Device-local Vulkan memory on discrete GPUs maps to that Vulkan device's independent pool. Non-local Vulkan memory, CPU anonymous buffers, owned portable host buffers and UMA Vulkan allocations all debit host. UMA is not extra RAM. Imported views retain existing lifetime semantics but are outside deterministic physical residency enforcement. Storage-backed weights remain storage/mapping domains, not compute backends or additional RAM. No total combines RSS, mapped size, pinned aliases and GPU heap observations.

Native Vulkan buffer cleanup now owns the buffer immediately after creation, so failures in allocation, mapping or binding unwind through its existing shared owner. Reservation cancellation follows native allocation failure; release follows native destruction. Upstream generic multi-buffer failure cleanup frees preceding successful buffers. The ledger also offers RAII transaction tickets for caller-owned multi-buffer acquisition; this is accounting, not an allocator replacement. Capacity reservations are serialized individually; a transaction can conservatively block another request but cannot overcommit. Semantic owner tags (KV versus graph versus bank) are not inferred at this lower seam: event categories are cpu-buffer, vulkan-backing and vulkan-host-owned.

## P2b audit correction and new coverage

CPU_REPACK backing is already covered: ggml_backend_cpu_repack_buffer_type_alloc_buffer delegates to the default CPU buffer allocator and retains its free callback/ledger identity. The earlier P2a table's exclusion of this backing was overly broad. No second charge is added. Repack.cpp has no separate heap payload allocation in its repacking kernels (the extra buffer-type metadata object remains ordinary heap). This audit does not certify every specialized CPU backend or repack numerical path.

Newly covered: CPU backend graph workspace (new[] work_data) and CPU graph-plan workspace, charged as cpu-workspace/cpu-plan-workspace. Growth destroys/releases the old workspace, reserves the replacement before allocation, and returns allocation failure on refusal. A nothrow native allocation failure cancels its reservation through existing RAII ownership. Plans/contexts free native memory before their charge member destructs. These are selective owned work arrays, not global malloc interception.

Unchanged exclusions: ggml_init context arenas outside backend buffers, arbitrary operator/STL temporary arrays, tokenizer/HTTP/model metadata, serialized prompt-cache vectors, native allocator metadata/page rounding, mappings/residency, externally owned pinning and driver internals. Owned Vulkan pinned/staging buffers retain the prior hooks. Logical views/suballocations still do not add a charge. Read MEMORY_LIFECYCLE.md for the quiescent staging trim and ownership evidence. No full-process or complete repack-configuration physical envelope is claimed.
