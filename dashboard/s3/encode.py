"""Materialize the release's exact feature functions, retaining row order."""
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
import yield_benchmarks as guide
import minot_benchmark as minot

WORK = Path("work")


def pack(batch):
    return np.packbits(np.stack([guide.fingerprint(*sides) for sides in batch]), axis=1)


def build(name):
    if name == "minot":
        minot.prepare(WORK / "minot.parquet")
        return
    path = WORK / f"{name}-yield-clean.parquet"
    table = pq.read_table(path, columns=list(guide.SIDES))
    batches = (list(zip(*(c.to_pylist() for c in b.columns))) for b in table.to_batches(512))
    result = np.empty((table.num_rows, 256), dtype=np.uint8)
    offset = 0
    with ProcessPoolExecutor(max_workers=int(os.getenv("SLURM_CPUS_PER_TASK", 4))) as pool:
        for block in pool.map(pack, batches):
            result[offset:offset + len(block)] = block
            offset += len(block)
            if offset % 20480 == 0:
                print(name, offset)
    if offset != guide.ELIGIBLE_ROWS[name]:
        raise ValueError("Feature count mismatch")
    np.save(WORK / f"{name}.npy", result)
    print(name, result.shape)


if __name__ == "__main__":
    for group in sys.argv[1:]:
        build(group)
