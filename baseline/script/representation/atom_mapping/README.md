# Nine atom mapping comparisons

A mapper receives the released reactant and product structures without atom
numbers. For each product atom it predicts the corresponding reactant atom.
The three methods receive exactly the same input string. The evaluation never
uses the mapper answers stored in the historical CSV files as predictions.

## Run the comparison

Use a dedicated Python 3.11 environment with RXNMapper v2
(`github.com/yvsgrndjn/RXNMapper_v2`, commit `bfa575b`, default model
`alberta_uspto_2800k`), PyTorch 2.16.0, transformers 4.46.3, RDKit 2026.9.3,
NumPy 1.23.5 and SciPy 1.15.3. RXNMapper v2 needs NumPy below 1.24, so keep it
apart from the main SynRXN environment. `requirements.txt` lists the packages.
The machine also needs a C++17 compiler and the nine files listed in
`sources.json` under `Data/release`. The observed model weight file has SHA-256
digest `3fd315bb4b9d3f056b51c771395f601c2dcd7db64dd75bf63e99d6ce1da3de72`.

Run this command at the project root. Use an empty working
directory for a clean reproduction. Reusing the same directory resumes the
completed batches. Only start one launcher per working directory.

```sh
bash baseline/script/representation/atom_mapping/run.sh .cache/s3-93/mapping9 cuda
```

Use `cpu` for a CPU-only run or `mps` on Apple Silicon. Device and software details are recorded for
each result. Cross-device equality has not been established.

1. `predict.py` checks the release file hashes, groups identical literal
   inputs and rejects any input with atom numbers. It never canonicalizes
   or shortens the reactions. Inputs above the model's 512-token limit get
   an explicit failure record. It applies the frozen model twice in evaluation
   mode, constructing a new model instance per table and repeat.
2. `decode.cpp` implements the RXNMapper greedy assignment from bidirectional
   attention in layer 10, head 5 and the original neighbor multiplier of 90.
   The indices start at zero. The code cross-checks native and Python
   decoding while a batch contains fewer than twelve recorded outputs,
   including any immediate token or length failures. Batches with twelve or
   more such failures skip this diagnostic. The compact
   encoder releases intermediate layer outputs early. Its first batch must
   produce exactly the standard attention values. The `--standard` option
   to `predict.py` uses the complete forward pass throughout.
3. `score.py` runs the control and alternative again on each repeat. The
   control picks the first unused atom of the same element and isotope.
   `assignment.py` implements the previous pilot method. It chooses atom pairs
   by solving a linear assignment problem and refines them with neighboring
   bonds. Only the scoring step reads the released answer.
4. `stereo.py` checks every released row in both passes. Where either the input
   or reference explicitly specifies stereochemistry, it checks a global graph
   match constrained to the proposed atom permutation. If the canonical
   alignment fails, it searches for an alternative and grades all methods using
   the verified orientation. The raw and verified logs are kept separately.
5. `collect.py` combines only tables with two complete passes and a stereo
   certificate. It checks the
   same IDs and reference exclusions in both, then computes the paired score
   differences in `paired.py`. It publishes a complete JSON snapshot by file
   replacement. `verify.py` independently checks every released row ID and
   input against the prediction and scoring ledgers. It recalculates the
   reported numbers and compares the alternative against the historical pilot.
6. Before a new prediction or scoring batch, the worker checks for at least
   10 GiB free. Interrupted temporary files are overwritten on resumption.
   No source or unrelated cache is removed.

## Read the scores

The primary score is the percentage of distinct comparable inputs on which
every predicted heavy atom pair agrees with at least one recorded answer.
A heavy atom is any atom other than hydrogen. The two extra rates in the
dashboard notes are valid prediction coverage across all inputs and agreement
among valid predictions on comparable inputs. A missing prediction counts as
a miss in the primary comparison. For example, if 100 inputs have comparable
answers, 90 receive valid predictions and 45 of those agree, the primary
score is 45%, coverage is 90% and agreement among valid predictions is 50%.

First, the released unmapped structures must equal the answer structures
after removing the labels, including stereochemistry. The scorer aligns
the atom indices using canonical output order. A predicted map must cover
every product heavy atom once and cannot reuse a reactant atom. Element and
isotope must match. Unused reactant atoms are allowed in Golden and USPTO3k.
Other tables require a complete two-sided correspondence.

The symmetry check accepts a prediction only when one consistent pair of
atom permutations preserves both endpoint structures and all predicted
pairs. The code first tests directly matching labels. It can reject pairs
in incompatible symmetry classes. It then tries a single-side permutation
and a canonical alignment of a graph joining both endpoints by their
proposed atom pairs. If needed it searches that graph for an exact matching
permutation and checks the two original endpoint structures. For stereo-sensitive
inputs, private matching properties constrain each atom to its paired index.
This checks the actual orientation without introducing new chemical atom labels. There is no enumeration cap. Recon3D repeated labels are
equivalence classes. Its partial THRS answer is excluded.

The paired comparison draws 2,000 bootstrap samples. Each sample reuses the
same input groups for the three methods. A FlowER group combines all inputs
from a parent path and joins parents sharing even one identical input.
For elementary steps, 2,401 rows lack numeric parent paths. Each of their
four release categories stays together in resampling. The earlier source
review found missing unchanged hydrogen species in 933 composite and 5,793
elementary records. Their heavy-atom results remain diagnostic. USPTO3k
reference selection used historical mapper correctness flags. Those scores
have a separate evidence limitation.

## Audit files

- `rxn/{1,2}/TABLE` stores one model pass per directory. Each gzip JSON line
  contains the SHA-256 digest of the exact input and either the product-to-
  reactant heavy-atom index vector or a failure reason.
- `scores/{1,2}/TABLE` adds the control and alternative vectors, validity
  indicators and one decision per released row. The method order is always
  RXNMapper, control, alternative. Both directories include metadata.
- `certified/{1,2}/TABLE` contains the final grades. The certificate in
  `certified/TABLE.json` records each changed row, its original and final
  grades, both ledger hashes and the code hash. For example, EnzymeMap
  row 15432 has a symmetric ring. A consistent stereo alignment exists,
  but the two methods that matched the initial atom order reverse the
  orientation. Both receive a miss on that row.
- `results.json` records counts, coverage, intervals, original and repeated
  values, the source digest and the method output digests. The hashes cover
  the ordered uncompressed records so gzip timestamps cannot change a verdict.
- The initial six smaller tables used the full forward pass. Table 4 changed
  to the compact encoder after 20,480 inputs of its first run. Its continuation
  manifest lists those earlier batches. The first four completed tables used
  the same exact joint symmetry search without the later fast witness tests.
  Their code digests stay attached to their original outputs.

To inspect an active run, open `prediction.log`, `score.log`,
`score-repeat.log`, `stereo.log` and `collect.log` in its working directory. The command below
rechecks only completed tables, without running inference again.

```sh
root=$PWD
cd .cache/s3-93/mapping9
PYTHONPATH="$root/baseline/script" python -B "$root/baseline/script/representation/atom_mapping/verify.py" --partial
```

The package versions used here are pinned in `requirements.txt`. Run
`progress.py` from the working directory to see completed batches of each
prediction and scoring pass. A separate GPU process can run a repeat using
`predict.py --repeat 2 --tables 3 5` if the primary process is restricted
to `--repeat 1` for those tables. The comparison here used that scheduling
for EnzymeMap and FlowER elementary. The log for this additional worker is
`prediction-repeat.log`. All workers use the same precision and model.

For the elementary table, the last part of scoring can be distributed across
CPU workers with `parallel_score.py --table 5`. Start only after both serial
workers have created their metadata and stopped. The collector and
prediction processes can continue. The scheduler checks the source digest,
package versions and exact scoring code before submitting unfinished
batches. It uses three CPU workers during prediction and up to five once
prediction has finished. Its `--check-only` mode compared a full batch of
4,096 records with serial scoring and required identical uncompressed bytes.
The same `verify.py` checks the combined results.

## Reconcile the initial and final test populations

Removing atom numbers can make two branches chemically identical. It can
also change the convention used for printing the orientation of a ring.
The initial comparison reproduced the pilot eligibility rule. The current
check recalculates stereo on the unnumbered molecules before trying an
alignment. The source files and predictions remain unchanged.

`reconcile.py` examines every recovered input directly against the original
structures. For each endpoint it verifies a bijection, atom identity,
isotope, charge, attached hydrogens, aromaticity, radicals, connectivity and
bond order. For a tetrahedral center it counts swaps needed to reorder
neighbors and checks the corresponding change of orientation. For a double
bond it compares the geometry after accounting for which neighbors specify
it. When removing a map number eliminates a stereo tag, the verifier must
also find a symmetry that exchanges the branches while preserving the other
orientations. A genuine orientation reversal fails these tests.

In `evidence.reconciliation`, `pilot_inputs` and `pilot_alt_hits` come from
the earlier summary. The historical eligibility rule is replayed on the
release to reconstruct the original IDs. `populations.common` gives the
current hit counts on that original set. `recovered` contains only added
inputs, and `final` is the denominator for all three reported methods.
`recovered_rows` identifies each source record and the checks for both
endpoints. `verify.py` checks the assignment method on the original population
before accepting the result on the expanded one. The saved repeat hashes
compare two fresh runs of this S3 experiment.

### Inputs recovered by the endpoint check

| Table | Pilot inputs | Additional verified inputs | Current matched inputs |
| --- | ---: | ---: | ---: |
| 1 BRENDA | 3,133 | 5 | 3,138 |
| 3 EnzymeMap | 47,620 | 17 | 47,637 |
| 68 E. coli | 217 | 2 | 219 |
| 71 USPTO3k | 2,906 | 19 | 2,925 |

For EnzymeMap, a separate replay using the historical package versions
recovered the same 15,634 assignment hits on the 47,620 initial inputs.
The current checker agreed on every one of the 47,954 previously comparable
rows. The 17 additional inputs gave RXNMapper 16 more hits, the control
zero and the assignment method four. Three unmatched structures remain
excluded. All current scores use the same 47,637 inputs.

In the two E. coli records, source IDs `ecoli_27` and `ecoli_255`, an exact
two-sided match preserves the relative orientation on the ring. Source
`ecoli_29` still has a different sulfur representation. The original source
review remains available as history.
