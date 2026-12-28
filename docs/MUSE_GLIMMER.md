# Muse Glimmer 1.5 on Apple Silicon

The Metal build of `strata-poly` runs one text request on Metal. Use the
[AtomicChat Muse Glimmer 1.5 GGUF release](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/tree/be525b363f07782fd30093f0cae6fe6dae9cee9d).
The two files take 15.64 GiB on disk. Keep room for the system and the engine's working memory.

* The main file is `Muse-Glimmer-1.5-30B-IQ4_XS.gguf`.
* The optional assistant is `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`.
  It needs the matching 1.5 model. The first release of Muse had a different assistant.

## Run one prompt

Use the Metal build prerequisites in [the Mac guide](MAC.md). Set `METAL_CPP_DIR`
to the directory containing `Metal/Metal.hpp` and `MODELS` to the directory containing the files.
Use Python with the Terminal's Jinja2 and regex packages.

```sh
cmake -S engine/metal -B build/muse -DCMAKE_BUILD_TYPE=Release \
  -DMETAL_CPP_DIR="$METAL_CPP_DIR" -DSTRATA_METAL_ENGINE=ON -DSTRATA_METAL_POLY=ON
cmake --build build/muse --target strata-poly -j 4
target="$MODELS/Muse-Glimmer-1.5-30B-IQ4_XS.gguf"
draft="$MODELS/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
python3 tools/muse_prompt.py build/muse/strata-poly "$target" "What is 23 times 17?"
python3 tools/muse_prompt.py build/muse/strata-poly "$target" "What is 23 times 17?" --draft-model "$draft"
```

The helper renders the GGUF chat template and prints the final message to the user.
It uses greedy decoding, low reasoning effort, a 4,096-token context and up to 256
new tokens. Increase `--max-new` if the model runs out of space before it answers.

## What the engine does

The text model has a dense feed-forward network. It uses local attention with
rotary positions and global attention without rotation. Both share the engine's
existing FP16 cache implementation for models with sliding windows.

With `--draft-model`, the worker sends the inputs to layers 2, 14, 26, 38 and 50
(zero-based) to the assistant. The assistant reads both selector tables directly
in Q4_0. The main model verifies the proposed tokens in order. The Metal attention
kernel supports four query heads per draft KV head and up to 32 queries per group.
This limits `--window` to 2 through 8, including the known first token. The assistant
file describes a full block of 16. Passing a smaller window can change its guesses.

This path covers single-sequence text. Images, tools, structured output, concurrent
requests, restored sessions and other GPU backends are outside its validation scope.
Treat the 1M context in the model metadata as a training limit. It does not describe
the amount of memory available on a Mac.

## Start the fixed Metal worker

The IQ4_XS preset uses a 4,096-token context, FP16 KV, one sequence, an
eight-position window and greedy decoding. Use it with the two GGUFs listed
above and a separate directory of Muse tree assets. The worker reads token IDs
on stdin, writes its response on stdout and does not open a network port.

```sh
python3 tools/muse_metal.py --worker build/muse/strata-poly --models "$MODELS" --assets "$ASSETS"
```

The asset directory contains the trained seven-node selector `selector.bin`
(MUSETR01, 1,634 FP32 parameters) and `vocab.bin` (70,659 little-endian int32
IDs). Keep these files separate from the engine and the GGUFs. To reconstruct
the vocabulary in an empty destination, use
`python3 tools/muse_vocab.py "$target" "$ASSETS/vocab.bin"`.
The launcher checks both asset hashes and the GGUF sizes. It fails on incompatible
assets. If the selector is unavailable, use the single-prompt helper above.

Send only greedy requests, for example `GEN 128 temperature=0 1,2,3`,
replacing the last field with the tokenized prompt. The worker adds up to 4,096
positions of current history to the draft vocabulary. It converts the top 16
candidates back to original token IDs before building the tree. The target
scores the full vocabulary. This preset leaves prompt caching at its usual
settings. Add `--show` to inspect the command without loading weights.

To disable the reduced vocabulary, send `QUIT` and restart with
`--full-vocab`. Supply the history again after restart. To switch off the tree
too, launch the original worker directly without the preset environment.
