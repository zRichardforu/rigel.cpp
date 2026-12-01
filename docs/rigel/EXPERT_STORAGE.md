# Experimental expert storage

src/rigel/expert-storage.{h,cpp} implements locate_expert, file_expert_reader, mapped_expert_reader and host_expert_cache. It is built only with LLAMA_BUILD_RIGEL. No public llama API or default inference behavior changes.

locate_expert reuses gguf_get_tensor_ne/type/size/offset and ggml_row_size. It validates a contiguous [columns, rows, experts, 1] bank, quantization block divisibility, complete bank length, original tensor alignment, selected index and actual file bounds. Offset addition and products are checked. Mixed types are evaluated independently. Tensor starts require GGUF alignment; individual packed slices need not independently meet that alignment. No padding or repacking is inserted. Unknown layouts fail.

Keys include caller-verified model identity, shard, tensor name, layer, original ID, type, absolute offset and packed length. The API can describe separate shard files; automatic shard discovery and sharded model execution are not implemented. A caller must dispatch each key to its correct immutable shard reader. Neither adapter discovers model shards from a filename or trusts a cached sidecar. Model files must remain unchanged during access; mmap cannot safely recover from concurrent file truncation.

The POSIX file adapter holds an open read-only file and uses pread in chunks up to 1 MiB. It checks current file size and offset representability, retries EINTR and positive short reads, and rejects zero-byte EOF and read errors. Cancellation is checked between reads. Windows uses serialized _fseeki64/fread on the same owned read-only FILE. No O_DIRECT, io_uring, system configuration changes or model writes occur. Windows/macOS compilation is not certified by Linux tests.

The mapping adapter holds an owner supplied by the existing loader/caller, checks bounds and copies exact bytes. It neither owns residency nor locks pages. Its purpose is a reference storage implementation. File length checks detect pre-read truncation; concurrent truncation after the check produces EOF in the explicit reader. A mapping reference may SIGBUS after external truncation, so only the explicit reader is suitable for a destructive fixture test.

Reproduce the full inventory (including every shape, absolute tensor range and every routed expert slice) without loading model weights into anonymous memory:

```sh
python3 scripts/rigel/storage_inventory.py "$MODEL" > inventory.json
sha256sum "$MODEL"
```

This uses upstream gguf-py and its existing numpy dependency. The output is diagnostic JSON, not a runtime sidecar. It includes all physical tensors, including optional MTP weights that the default loader may ignore. Q4KM_BASELINE.md separates the file inventory from observed active-loader payload.

The replay executable samples IDs 0, middle and last from each physical routed bank, comparing both bytes and native CPU MUL_MAT outputs against the original mapping with identical deterministic activations. It does not force any routing in inference. Q4 replay covers 123 banks including the optional MTP block; the IQ1 regression covers 120 banks. It does not exhaustively replay all 256 experts or test scaled expert graphs.
