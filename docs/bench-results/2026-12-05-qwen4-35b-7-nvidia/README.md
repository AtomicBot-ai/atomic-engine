# Qwen4-35B-A3B on 7 NVIDIA cards: Atomic Engine vs llama.cpp vs Strata (05.12.2026)

Seven vast.ai boxes with one card each (RTX 5090, 4090, 3090, 4070, 3060, 4060 Ti, 4060), rented on 05.12.2026 and destroyed after the runs. Every engine had the whole card. The raw logs are in [AtomicBot-ai/strata-benchmarks](https://github.com/AtomicBot-ai/strata-benchmarks/tree/main/nvidia-7-cards-qwen4-35b-2026-12-05): every streamed chunk with VRAM and RAM samples every 0.25 s, the server logs and a manifest per run with the command line, GPU, driver and file hashes.

<img src="speed-chart.png" width="560" alt="Qwen4-35B-A3B decode speed on 7 NVIDIA GPUs: Atomic Engine, llama.cpp and Strata">

## Results

Warm decode in tokens per second, then the mean VRAM of the engine process in GiB while the answer streamed. Bold is the fastest on that card. The last two columns divide our speed by llama.cpp with default flags and by the faster of its two setups.

| Card | Atomic Engine | llama.cpp | llama.cpp, MTP 2 | Strata | vs llama.cpp | vs faster llama.cpp |
|:-|-:|-:|-:|-:|-:|-:|
| RTX 5090 32 GB | **417.2** · 20.9 | 206.7 · 18.5 | 291.6 · 19.6 | 283.8 · 19.0 | 2.02x | 1.43x |
| RTX 4090 24 GB | **299.3** · 20.7 | 147.5 · 18.3 | 235.8 · 19.5 | 238.2 · 18.4 | 2.03x | 1.27x |
| RTX 3090 24 GB | **221.3** · 20.6 | 118.3 · 18.2 | 178.8 · 19.3 | 191.2 · 18.2 | 1.87x | 1.24x |
| RTX 4070 12 GB | 117.3 · 11.2 | 39.1 · 10.5 | 19.5 · 10.9 | **122.9** · 11.0 | 3.00x | 3.00x |
| RTX 3060 12 GB | 77.8 · 11.3 | 24.9 · 10.6 | 23.6 · 10.9 | **83.5** · 11.1 | 3.12x | 3.12x |
| RTX 4060 Ti 8 GB | **74.2** · 7.1 | 28.1 · 6.6 | 31.3 · 6.9 | 41.1 · 7.0 | 2.64x | 2.37x |
| RTX 4060 8 GB | **41.5** · 7.3 | 16.0 · 6.7 | 15.5 · 7.0 | didn't run | 2.59x | 2.59x |

## Request

The same request for every engine through the OpenAI chat API. The prompt (80 tokens) asks for a complete Tetris game as one HTML file. `max_tokens` 512, temperature 0, thinking off, streamed. Each server start gets one cold request and then a warm one. The table uses the warm one: decode tokens per second after the first token, as the server reports it.

## Engines

- **Atomic Engine:** `strata-poly` built from this repository at [`d4e2ec90f`](https://github.com/AtomicBot-ai/atomic-engine/commit/d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8) with `-DSTRATA_GEOMETRY=q4_lite`, on AtomicChat AD-IQ3_S (31 GB): `strata-poly --serve --model Qwen4-35B-A3B-AD-IQ3_S.gguf --max-context 32768`
- **llama.cpp** v1.1.1 (`1579b02`) with default flags on the same file: `llama-server -m Qwen4-35B-A3B-AD-IQ3_S.gguf -c 32768 -np 1 --jinja`
- **llama.cpp, MTP 2:** the same plus `--spec-type draft-mtp --spec-draft-n-max 2`.
- **Strata** 0.1.74 on Unsloth UD-IQ3_XXS (28.7 GB), because it can't load AD-IQ3_S: `strata launch --model ud-iq3_xxs --family qwen4-35b-a3b --vision off --context 32k`. On the RTX 4060 box its model setup failed, so that card has no Strata number.

## Limits

One run per engine on each card and one prompt, so small gaps (a few percent) are noise. This measures speed only, not answer quality.

## Files

- `speed-chart.png`: the chart above.
- `results.csv`: one row per card and engine with warm and cold decode, TTFT, peak VRAM, peak host RAM, MTP acceptance, the run folder in the raw logs and the model and prompt hashes.
- `summary.json`: every card and engine with warm and cold tokens per second, TTFT, peak VRAM, peak host RAM and MTP acceptance. It also holds runs not shown here: the prebuilt `atomic` release and a mode limited to about 7.8 GB of VRAM (`budget`).
