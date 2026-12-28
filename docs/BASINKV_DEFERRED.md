# Deferred compression for one CUDA Qwen4 request

**Known accuracy regression.** On Legion the combined mode returned exactly the required digits on two failing 64K prompts, but selected the wrong depot on a previously correct 32K prompt. Keeping stock stream and PLE arithmetic recovered the 32K answer and brought back Markdown on the 64K order prompt. Keep this mode off for normal use.

Experimental and opt-in. Set `STRATA_BASINKV_DEFER=1` with `--basinkv --basinkv-index qsa --basinkv-kv-quant int8 --no-graphs --no-draft`. The existing single-sequence text restrictions apply. Leave the variable unset for the original path.

The mode also selects the Qwen4 mixing, PLE, index and sparse attention arithmetic adapted from atomic-engine c297bf19. Small differences in pool scores can change the selected rows. Changing archive precision alone did not reproduce that reference in earlier experiments.

Until the first logits request, attention reads FP16 through the final prompt row, even when that row arrives alone. The code and scale allocations are still unused and hold the beginning of each FP16 array. Additional pinned pages grow with the remaining rows. For each layer the transition restores both arrays into the existing GPU stage and synchronizes the stream before freeing pages or overwriting archive bytes. It then imports the rows in batches using the ordinary INT8 writer. Later decode reads use the normal archive and hot tail. This conversion adds first-token work. The original FP16 history cannot be recovered for another turn.

For 65,536 input rows and capacity 66,048, each of ten layers has two arrays of 512 half values per row. After reusing code and scale space, each array needs 125 additional 256 KiB pages. This gives 625 MiB of temporary payload. The log counts page bytes only. Driver overhead, allocation granularity and peak process commit need separate measurement. The estimate changes with capacity and input length.

The focused GPU test is `poly_basinkv_test --deferred-prompt`. It checks FP16 staging across allocation boundaries, a final single row, two layers, archive reconstruction and the next append. Model output, timing and memory require a separate Legion run. This mode does not implement session reuse, rollback or concurrent requests.
