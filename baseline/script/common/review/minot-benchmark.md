# Minot borylation conversion benchmark

The yield evaluation uses one benchmark for the four Minot campaigns in tables 53–56. The target is the fraction of starting material converted to monoborylated product, as measured by LC–MS. Each row represents one experimental well. Separately measured replicate wells are preserved.

The four campaigns supply 5,992 LC–MS screening wells. The clean benchmark includes 5,968 wells and 93 starting materials. Its Parquet metadata identifies the 24 excluded rows whose catalyst structures fail standard graph parsing. It also records the four source file hashes. The 873 pre-AL literature rows use mixed measurement methods and sit outside this benchmark.

## Inputs and split

The baseline uses these four SMILES fields, in order.

1. `reactant_smiles` contains the starting material.
2. `reagent_smiles` contains the reagents and any recorded molecular additives.
3. `catalyst_system_smiles` contains the dot-separated catalyst and separately added ligand. Four wells use the catalyst alone because the ligand field is blank.
4. `solvent_smiles` contains the recorded solvent or solvent mixture.

Each field supplies a 512-bit pooled WL fingerprint using radius 2, parity folding and seed 1. Concatenate the blocks to obtain 2,048 input bits. The `wl_bits` column stores these features as 256 bytes per row in big-endian bit order. The baseline uses molecular structures available before the experiment. Numerical conditions, campaign labels, and identifiers serve as contextual or provenance information. The conversion wells supply no product structures.

The primary evaluation randomizes whole canonical starting-material groups within each campaign with seed 42. Every well for a starting material goes into the same partition.

| Partition | Starting materials | Wells |
|---|---:|---:|
| Train | 75 | 4,880 |
| Validation | 9 | 514 |
| Test | 9 | 574 |

Use the chronological split for a separate experiment on later-round transfer. Pre-AL and AL1 supply 4,054 training wells, AL2 supplies 954 validation wells, and AL3 supplies 960 test wells. The AL3 review records a duration conflict between the paper and the deposited data.

## Baseline and scoring

Fit a **2,048 → 512 → 1 MLP** with a ReLU hidden layer and a scalar output. Use Adam with learning rate 0.001, weight decay 0.0001, batch size 256, and seed 42. Standardize the conversion target using training statistics and optimize mean squared error for up to 200 epochs. Select the checkpoint with the lowest validation loss, using patience 15. Convert predictions back to the original fraction scale before scoring.

The primary score is **test MAE in percentage points**. Also report RMSE, coverage, and substrate-macro MAE, which gives each held-out starting material equal weight. The scorer includes a constant training-median reference on the same test wells. It expects one finite prediction in fraction units per test record and scores the submitted values as given.

## Prepare and score

Run from the SynRXN checkout with PyArrow, RDKit, SynKit, NumPy, and SynRFP available. The feature export was verified with the sibling SynRFP checkout at `a37c2e19bc26228f2808d2c6a0e50bb3738c2fa4`.

```sh
PYTHONPATH=.:../SynRFP python3 -B baseline/script/common/review/minot_benchmark.py prepare
PYTHONPATH=. python3 -B baseline/script/common/review/minot_benchmark.py score predictions.csv
```

The prepare command writes `.cache/synrxn/benchmark-types/yield-synrfp/Minot-borylation-clean.parquet`. It checks the source hashes, preserves experiment identifiers, and verifies substrate separation before writing. Unpack a batch of `wl_bits` into an input matrix with `numpy.unpackbits(numpy.frombuffer(b"".join(batch), dtype=numpy.uint8).reshape(-1, 256), axis=1, bitorder="big")`.

The prediction CSV columns are `record_id,prediction`. Scoring defaults to the random split. Pass `--split chronological_split` when evaluating the separate AL3 holdout.
