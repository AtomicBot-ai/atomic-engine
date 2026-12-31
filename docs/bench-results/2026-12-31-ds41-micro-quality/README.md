# DeepSeek V4.1 Flash 1214 quality with MICRO B40 vs Full

**MICRO B40 scored 3.3 percentage points lower on 1,000 MMLU-Pro questions.** On Python tasks, the ranking changed when we restored imports from the prompts. The code results do not establish an advantage for either mode.

We ran the same 1,264 prompts twice in atomic-engine, once with all six routed experts (Full) and once with MICRO B40 selecting which expert computations to skip. Both modes used the same GSQ-RCO IQ2_XXS weights and DSpark draft.

| Task | Full | MICRO B40 | B40 − Full | Lost / gained | 95% paired interval |
|---|---:|---:|---:|---:|---:|
| [MMLU-Pro](#mmlu-pro) · direct choice | 660/1,000 (66.0%) | 627/1,000 (62.7%) | −3.30 pp | 61 / 28 | −5.10 to −1.50 pp |
| [HumanEval](#humaneval) · Python pass@1 | 143/164 (87.2%) | 149/164 (90.9%) | +3.66 pp | 5 / 11 | −1.22 to +8.54 pp |
| [GSM8K](#gsm8k) · final number | 98/100 (98%) | 97/100 (97%) | −1.00 pp | 1 / 0 | −3.00 to 0.00 pp |

A loss is a correct Full answer that B40 got wrong. A gain is the reverse. Differences are in percentage points (pp). We report each test separately.

[Per-task scores](paired.csv) · [All 2,528 answers](raw/responses.jsonl) · [Summary and statistics](summary.json) · [Reproduce the comparison](reproduce/README.md)

![Paired MMLU-Pro and HumanEval scores, including a separate check with missing imports restored](quality.png)

**[Follow-up with reasoning enabled](reasoning/README.md)** · On 100 of the same questions with a 2,048-token budget, Full scored 81/100 and B40 scored 66/100. In 14 of the 15 losses, B40 ran out of tokens before giving a final answer. This separate experiment does not change the scores above.

## MMLU-Pro

We asked for one uppercase letter with a limit of eight output tokens. After seeing the first 280 pairs, we extended the same sampling order across all 14 subjects. Each question counts once.

| Sample | Full | B40 | B40 − Full |
|---|---:|---:|---:|
| First 280 | 186 | 181 | −1.79 pp |
| Next 720 | 474 | 446 | −3.89 pp |
| All 1,000 | 660 | 627 | −3.30 pp |

**The gap persisted when both modes returned a letter.** Full hit the token limit 25 times and B40 hit it 48 times. We counted cutoffs as wrong. On the 945 questions where both finished, Full scored 648 and B40 scored 625. The other 55 questions accounted for 10 of the 33 net losses. This breakdown cannot tell us what a longer generation would have produced.

The exact two-sided McNemar p value was 0.00061 for the 1,000 pairs and 0.00062 for the 720 new pairs. This measures direct answers on a [balanced subset](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), with no examples or reasoning instructions. Scores from other prompting protocols are not directly comparable.

## HumanEval

We requested a standalone Python solution with imports for each of the [164 tasks](https://github.com/openai/human-eval). Each mode had one attempt and 1,024 output tokens. Neither hit the limit. We ran the supplied tests in separate offline containers. B40 passed six more tasks on the first attempt (exact p = 0.210).

**Missing imports explain the change in ranking.** After scoring, we inspected exceptions and restored only missing import lines already present in the prompt. That fixed [14 Full answers](raw/extension/full-imports.jsonl) and [5 B40 answers](raw/extension/b40-imports.jsonl). On the same generations, Full then passed 157/164 and B40 passed 154/164 (−1.83 pp, 95% interval −4.88 to +1.22 pp). This diagnostic does not change the original pass@1 scores. These short Python exercises tell us little about editing an existing project.

## GSM8K

On [100 math problems](https://github.com/openai/grade-school-math), only one pair differed in correctness. In item `g306`, the bakery has 20 loaves left. The reference and Full divide all 20 between two periods, giving 10 in the afternoon. B40 divides half of the 20 between the periods, giving 5. We kept the published key despite the ambiguous wording. With one changed pair the interval is especially unreliable. Neither mode hit the 384-token limit.

## Configuration and limits

- [atomic-engine 1e14e329f](https://github.com/AtomicBot-ai/atomic-engine/commit/1e14e329f80d26abd27d14e924448c2380fd9716), [pinned model files](model.json), Linux 6.8, Ubuntu 24.04, CUDA 13, driver 620.70.06, one RTX PRO 6000 Blackwell Workstation Edition (97,887 MiB), Ryzen 9 9950X, container RAM limit 241.2 GiB.
- Greedy decoding, temperature 0, seed 1, thinking disabled, context 8,192, 16 expert threads, no prompt reuse. B40 applied to prompt processing and verification. Both modes disabled dynamic expert replacement. The [worker records](raw/runs.json) confirm the selected modes, `verify_swap=0` and context.
- Intervals resample matched pairs within subjects 20,000 times. Public tasks may overlap with training data. The [earlier throughput measurements](../2026-12-30-r21/README.md#micro-and-expert-caching) used different machines and prompts. This comparison does not isolate quantization loss or measure speed, other models, other backends or long conversations.

## Recalculate locally

From this directory, with Python 3 and NumPy installed, run `python3 score.py`. This reads the saved answers and test verdicts offline. It needs no GPU and executes no generated code. Use `python3 score.py --out /tmp/ds41-scores` to write fresh CSV and JSON files. See [the protocol](reproduce/README.md) for the sampling order, exact prompts, raw logs and independent reruns.
