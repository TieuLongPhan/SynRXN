# EnzChemRED2024 test results

GPT-5.6 Luna, low reasoning effort, 320 independent requests. The runner
and prompts are in synrxn/benchmarks/enzchemred.py. Run
`python -m synrxn.benchmarks.enzchemred --score-only` from the repository root
to reproduce scores.json using the saved responses.

| Target | Micro-F1 | Macro-F1 | Valid responses | Exact matches | Extra predictions | Missed labels |
|---|---:|---:|---:|---:|---:|---:|
| Entity spans and types | 63.16% | 63.47% | 109/109 | 1,964 | 1,198 | 1,093 |
| Relations | 16.73% | 18.49% | 106/109 | 83 | 419 | 407 |
| Corrections | 33.70% |  | 211/211 | 46 | 125 | 56 |

The model restored 46 of 102 deleted relations. It proposed a different
relation in 49 cases and returned no edit in seven. It proposed edits to
76 of 109 clean records, a false-edit rate of 69.72%.

Three extraction responses referenced invalid entity indices. Their entities
were scored and their relation outputs counted as missing. Matching repeated
mentions to character offsets is ambiguous. A check with reference mentions
in reading order recovered 3,049 of 3,057 spans. The set-based scorer counted
490 unique reference relations across 109 documents.

The 320 saved predictions recorded 3,590,804 input tokens, including 2,703,360
cached tokens, and 227,927 output tokens, including 189,422 reasoning tokens.

## All models

The same 320 cases, prompts and scorer for every model. `python baseline/script/data/enzchemred_boards.py`
rebuilds the Data leaderboards from the saved runs.

| Model | Entity micro-F1 | Relation micro-F1 | Correction micro-F1 | False-edit rate | Valid responses |
|---|---:|---:|---:|---:|---:|
| Gemini 4 Hydrogen (low effort) | 84.95% | 51.86% | 67.57% | 27.5% | 320/320 |
| Claude Haiku 5.5 | 75.50% | 29.10% | 30.53% | 60.2% | 317/320 |
| GPT-5.6 Luna (low effort) | 63.16% | 16.73% | 33.70% | 69.7% | 317/320 |

The models run through three different command-line wrappers (Codex, Claude Code, Antigravity) and have
different reasoning settings, so each row is a complete setup and the differences are not only the model.
Claude Haiku 5.5 ran through Claude Code with no tools and a one-line system prompt
(`python -m synrxn.benchmarks.enzchemred --model claude-haiku-5-5`), with no reasoning effort set.

| Model | Input tokens | of which cached | Output tokens | of which reasoning |
|---|---:|---:|---:|---:|
| Gemini 4 Hydrogen (low effort) | 4,328,243 | 311,923 | 353,692 | 315,644 |
| Claude Haiku 5.5 | 638,488 | 9,749 | 1,039,945 | not reported |
| GPT-5.6 Luna (low effort) | 3,590,804 | 2,703,360 | 227,927 | 189,422 |

Restoring the one deleted relation: Gemini found 75 of 102, Haiku 40 and Luna 46. Gemini proposed an edit to
30 of 109 clean records, Haiku to 65 of the 108 it answered and Luna to 76 of 109.
