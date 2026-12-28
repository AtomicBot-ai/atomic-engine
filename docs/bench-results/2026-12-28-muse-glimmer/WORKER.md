# Muse Glimmer 1.5 worker log excerpts

These are selected lines from the longer BigCodeBench/760 measurements in the [comparison](MATRIX.md). They come from the development builds used for the individual rows. Some builds used explicit settings or diagnostics. The 3070 ran with a 4,096-token context and the other devices used 16,384. The first fields after DONE are output count, input count, prefill ms, decode ms, stop reason, accepted proposals, offered proposals and reused input count. The first token belongs to prefill.

## RTX 3060

~~~text
strata-poly: Muse Auto: 16384 context, 166 MiB above 4K for KV and scratch, 10445 MiB weight budget, prompt batch 128, MMQ 1
strata-poly: Muse Auto: 11689 MiB free, 10445 MiB weight budget, 52/52 GPU FFN, GPU only, window 4, context 16384
Muse repeat net MUSERP01 enabled (1601 parameters)
DONE 500 8192 23070.4 20581.4 length 53 290 0 0 0 0 0 0.0 8192 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `d997319768d104d0f211502aa734d57b310f8aa861bf476b98a946c5e6e32836`.

## RTX 3070

~~~text
strata-poly: Muse Auto: 4096 context, 10 MiB above 4K for KV and scratch, 6721 MiB weight budget, prompt batch 32, MMQ 1
strata-poly: Muse Auto: 7679 MiB free, 6721 MiB weight budget, 50/52 GPU FFN, CUDA streaming, window 4, context 4096
Muse FFN prefetch layers 25,51, three slots, 6677/6717 MiB budget
Muse repeat net MUSERP01 enabled (1601 parameters)
DONE 500 3584 10880.1 12617.5 length 67 229 0 0 0 0 0 0.0 3584 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `9812614507769b5dc10a516099358fcc12ca8713954927502c8bee3b3b25f7e1`.

## RTX 3090

~~~text
strata-poly: Muse Auto: 16384 context, 742 MiB above 4K for KV and scratch, 19928 MiB weight budget, prompt batch 512, MMQ 1
strata-poly: Muse Auto: 23861 MiB free, 19928 MiB weight budget, 52/52 GPU FFN, GPU only, window 8, context 16384
Muse DFlash2 packed verification, 8 rows, IQ2_XXS warps 2, shared prefix keys, paired FFN (4 warps)
Muse neural tree 1634 params, 7 nodes
Muse fast prefill used SWA=0 IQ2_XXS 128x128 gate/up=1 down=1
DONE 500 8192 6955.9 7497.5 length 354 1022 0 0 0 0 0 0.0 8192 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `4401761c9b0d4b613ff4a60f4260f191952e20df9f406a5a35b2fba15eded03d`.

## RTX 4090

~~~text
strata-poly: Muse Auto: 16384 context, 742 MiB above 4K for KV and scratch, 19882 MiB weight budget, prompt batch 512, MMQ 1
strata-poly: Muse Auto: 23686 MiB free, 19882 MiB weight budget, 52/52 GPU FFN, GPU only, window 8, context 16384
Muse DFlash2 packed verification, 8 rows, IQ2_XXS warps 1, shared prefix keys, paired FFN (4 warps)
Muse neural tree 1634 params, 7 nodes
DONE 500 8192 3419.2 3615.5 length 354 1022 0 0 0 0 0 0.0 8192 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `4401761c9b0d4b613ff4a60f4260f191952e20df9f406a5a35b2fba15eded03d`.

## RTX 5060 Ti

~~~text
strata-poly: Muse Auto: 16384 context, 742 MiB above 4K for KV and scratch, 11647 MiB weight budget, prompt batch 512, MMQ 1
strata-poly: Muse Auto: 15708 MiB free, 11647 MiB weight budget, 52/52 GPU FFN, GPU only, window 8, context 16384
Muse DFlash2 packed verification, 8 rows, IQ2_XXS warps 8, shared prefix keys, paired FFN (4 warps)
Muse neural tree 1634 params, 7 nodes
DONE 500 8192 9716.2 9772.7 length 346 1078 0 0 0 0 0 0.0 8192 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `32d61d2de59f01408cfef53c30dc71d2d458ea68c1c2fe81d3a69e6a6799f5df`.

## RTX 5090

~~~text
strata-poly: Muse Auto: 16384 context, 742 MiB above 4K for KV and scratch, 27911 MiB weight budget, prompt batch 512, MMQ 1
strata-poly: Muse Auto: 31601 MiB free, 27911 MiB weight budget, 52/52 GPU FFN, GPU only, window 8, context 16384
Muse DFlash2 packed verification, 8 rows, IQ2_XXS warps 8, shared prefix keys, paired FFN (4 warps)
Muse neural tree 1634 params, 7 nodes
Muse fast prefill used SWA=1 IQ2_XXS 128x128 gate/up=1 down=1
DONE 500 8192 2275.5 3352.6 length 343 1092 0 0 0 0 0 0.0 8192 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `f5b1df7024b3a1d3afad63f856d2982cfb20af982f64ef55dc2032a97ee9bda9`.

## NVIDIA GB10

~~~text
strata-poly: Muse Auto: 16384 context, 742 MiB above 4K for KV and scratch, 38322 MiB weight budget, prompt batch 512, MMQ 1
strata-poly: Muse Auto: 41368 MiB free, 38322 MiB weight budget, 52/52 GPU FFN, GPU only, window 8, context 16384
Muse DFlash2 packed verification, 8 rows, IQ2_XXS warps 2, shared prefix keys, paired FFN (4 warps)
Muse neural tree 1634 params, 7 nodes
DONE 500 8192 10287.8 11945.3 length 327 1211 0 0 0 0 0 0.0 8192 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `1e6b775191c7b36b25aba5771b0d0cf7a1fe5143582d222519459b17e94a38f3`.

## M4 Max

~~~text
Muse neural tree 1634 params, 7 nodes
Metal shader poly_muse_ring4 bytes=44015 pos=8192 window=2048 ring=2176 splits=17
DONE 500 8192 41352.9 9609.4 length 356 1008 0 0 0 0 0 0.0 8192 0
~~~

Output ID SHA-256 (comma-separated decimals, no newline) `26feabceab6e724e393240611ea4e1689513ba4ec72e7f3fe921ebb20231554d`.
