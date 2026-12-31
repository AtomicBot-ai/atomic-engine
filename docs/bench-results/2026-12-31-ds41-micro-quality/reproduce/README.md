# Reproduce the MICRO quality comparison

The [report](../README.md) compares one generation per mode on each of 1,264 unique prompts. The two measurement phases share a binary and model. The scripts here combine the original pilot and extension runners so that they can share one working directory.

## Check the scores without running the model

Start in the report directory, one level above this file. Use Python 3.11 and NumPy 2.2.5. Matplotlib 3.10.1 is only needed for the chart.

```sh
report="$PWD"
work=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
python3 score.py --out "$work"
diff -u paired.csv "$work/paired.csv"
diff -u summary.json "$work/summary.json"
(cd "$work" && python3 "$report/reproduce/chart.py")
```

[score.py](../score.py) checks modes, binary identity, context, input hashes, token counts, prompt reuse and the digests of the Python submissions. It scores the decoded answers against the saved keys and uses the recorded HumanEval verdicts. It never runs submissions.

- [tasks.jsonl](../raw/tasks.jsonl) lists the ID, subject, expected answer or function name, valid choice letters and SHA-256 of the comma-separated input IDs. [responses.jsonl](../raw/responses.jsonl) contains each decoded response. Join by ID and mode.
- [runs.json](../raw/runs.json) gives the command, binary and input digests, timestamps and selected worker settings. Worker paths are relative to the run directory.
- The [pilot](../raw/pilot/) ran B40 on 280 choices, Full on those choices and 100 arithmetic tasks, then B40 on arithmetic. The [extension](../raw/extension/) ran B40 on Python, Full on Python and 720 new choices, then B40 on the new choices. The files named after each run preserve the output IDs, worker DONE fields and elapsed seconds. File suffixes m, g and h denote choice, arithmetic and Python respectively.
- In [paired.csv](../paired.csv), `pred` is the parsed answer or test verdict, `ok` is the primary binary score, `finish` is the stop reason and `n` includes the end marker when emitted. The two `with_imports` columns describe a separate diagnostic.

## Sampling and scoring

[prepare.py](prepare.py) pins each source revision and file hash, including the tokenizer. It wraps user text in the DeepSeek 1214 template with thinking disabled. No examples, reference answers or test cases were added to the prompts. The HumanEval task descriptions retain their original examples.

- **MMLU-Pro** uses test IDs prefixed with `m`. Sort each subject by the SHA-256 of UTF-8 `micro1214:<question_id>`. Interleave the 14 subjects alphabetically. The first 1,000 give 72 items in each of the first six subjects and 71 in each of the other eight. Accept one valid uppercase letter with optional surrounding whitespace.
- **GSM8K** uses zero-based test row indices prefixed with `g`. Take the first 100 by ascending SHA-256 of `gsm1214:<index>`. Ask for a brief solution and compare the decimal after `####` on the final line, allowing grouped thousands. No credit for reasoning alone.
- **HumanEval** uses all 164 Python problems in numeric order, prefixed with `h`. Strip one outer Markdown code fence if present. The submission must define the requested function and supply its imports and helpers. The test namespace has the original problem's helper definitions. Test coverage varies. For example, task 33 partly compares the candidate with itself. We count a test pass only when the check function completes. A later diagnostic adds back missing import lines from the prompt only on exceptions. It uses no new generations.
- Cutoffs and unparseable answers count as wrong. The effect in percentage points is 100 × (gains − losses) / pairs. For each dataset sample matched pairs with replacement within each subject, using one group for each of the Python and arithmetic tests. Use NumPy seed 1214, 20,000 draws and the 2.5th and 97.5th percentiles. Exact two-sided McNemar tests use only the pairs with a change in correctness. P values are exploratory, without a multiple-testing adjustment. An interval spanning zero cannot demonstrate equivalence.

## Rebuild the inputs

Continue in the same shell with tokenizers 0.22.2 and pyarrow 24.0.0 installed. This downloads public test sets and a tokenizer into the temporary directory. The script prints input digests for comparison with runs.json.

```sh
cd "$work"
python3 "$report/reproduce/prepare.py"
cmp tasks.jsonl "$report/raw/tasks.jsonl"
```

## Optional fresh inference

Use the [measured revision](https://github.com/AtomicBot-ai/atomic-engine/tree/1e14e329f80d26abd27d14e924448c2380fd9716). On the Linux CUDA 13 build host the SM120 build commands from the repository root were

```sh
cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_GEOMETRY=flash_next -DSTRATA_POLY_NEMOCHONK=ON
cmake --build build --target strata-poly -j 12
```

Place the binary in `$work/bin/head/strata-poly`. Fetch the seven base shards, DSpark and the MICRO head from the repository in [model.json](../model.json), using each listed revision, size and digest. Place the GGUFs under `$work/weights/` preserving subdirectories and the MICRO binary directly in `$work/kit/`. The prior is built in. Allow about 258 GB for weights. With a separate GPU host send only the tokenized input files, runner and model manifest alongside the binary and weights. Copy the two run directories back before decoding.

In a clean environment with no STRATA_ overrides, run these from the temporary directory. The original run order and token budgets are fixed. No prompts share a conversation. Disabling dynamic replacement also disables automatic cache packing and B40 prefetching in this revision.

```sh
cd "$work"
cp "$report/model.json" .
python3 -u "$report/reproduce/run.py" pilot
python3 -u "$report/reproduce/run.py" extension
python3 "$report/reproduce/decode.py"
```

## Optional independent Python checks

**Treat generated Python as untrusted.** Use a disposable isolated machine with Docker. Never run submissions directly on the host. [codecheck.py](codecheck.py) uses a separate offline, read-only container per completion with an unprivileged user, no host mounts, no capabilities, one CPU, a three-second soft CPU limit, a seven-second alarm and 256 MiB RAM. Python 3.12 runs in isolated mode. The original checks used Docker Desktop on Apple Silicon. The test harness is intended for benchmark samples and cannot defend against deliberate attempts to fake a test result.

To check the archived samples without fresh inference, first rebuild the inputs as above. Copy the contents of `$report/raw/` into `$work/` **excluding** the *-checks.jsonl and *-imports.jsonl verdict files. Those files cache completed checks. For fresh inference use the existing working directory without copying any archived results.

```sh
cd "$work/extension"
cp ../human.parquet ../tokenizer.json .
docker pull python@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89
python3 "$report/reproduce/codecheck.py"
python3 "$report/reproduce/imports.py"
cd "$work"
python3 "$report/score.py" --raw "$work" --out "$work/rescored"
```
