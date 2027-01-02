# EnzChemRED GPT benchmark

Run from the repository root with PyArrow and a signed-in Codex CLI.

```sh
python -m synrxn.benchmarks.enzchemred
python -m synrxn.benchmarks.enzchemred --score-only
```

The first command runs 320 independent requests with GPT-5.6 Luna at low
reasoning effort. It resumes from saved predictions and checks the input
and prompt digest for each case. The second command reads the saved answers
and scores them locally without model calls. The default output directory is
`results_benchmark/gpt-5.6-luna`. Use a new output directory for a fresh run.

The official test split contains 109 documents with titles and abstracts.
The curation split contains 109 clean records and 102 records with one
deleted relation. Each request receives a single case. The runner omits
the case ID, split, corruption flag, provenance and reference labels.
The model receives the candidate annotations for curation.

Entity matching uses the literal mention, its type and its location.
The decoder assigns positions in reading order, allowing nested mentions.
Repeated phrases can be ambiguous. A check using the reference mentions
in reading order recovered 3,049 of 3,057 exact spans.

Relation matching requires the relation type, both chemical mentions in
either order and the full set of converter mentions. Curation uses the
same matching rule with candidate IDs. The reference edit is the relation
present in the corrected record and missing from the candidate. A valid
empty response represents no edit. False-edit rate uses valid responses
on clean cases. Missing and malformed answers count against coverage.

The runner uses SynRXN's registered metrics for all three variants.
Results are local because the leaderboard catalog has no evaluation IDs
for these two tasks.

Data from [EnzChemRED2024](https://doi.org/10.5281/zenodo.11067998)
under CC BY 4.0.
