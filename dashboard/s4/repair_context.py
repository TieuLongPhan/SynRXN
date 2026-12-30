"""Regenerate only the HiTEA sensitivity input, including from an unpatched 1.5.0 tree."""
import csv
import gzip
import json
from pathlib import Path

from prepare import RAW,REPAIR,check,sha,h,reserve,table
from features import REPAIR_SHA
from synrxn.reconstruction.families.outcomes.yield_conversion._normalize import (
    _join,_hash,_json,deterministic_csv,
)

COLUMNS={
    "catalyst_1_smiles":"catalyst_1_ID_1_SMILES",
    "catalyst_1_id_2_smiles":"catalyst_1_ID_2_SMILES",
    "catalyst_2_smiles":"catalyst_2_ID_1_SMILES",
    "catalyst_2_id_2_smiles":"catalyst_2_ID_2_SMILES",
}


def rebuild(output):
    reserve()
    check(sha(RAW)==h.RAW_SHA256,"Unexpected HiTEA CSV")
    check(not output.exists() and output.resolve().parent==Path.cwd().resolve(),"Use a fresh local output")
    with RAW.open(encoding="utf-8-sig",newline="") as raw, gzip.open(table("hitea"),"rt",newline="") as release:
        with deterministic_csv(output) as writer:
            for row,orig in zip(csv.DictReader(release),csv.DictReader(raw),strict=True):
                check(row["source_record_id"]==orig["REACTION_ID"].strip(),"Source order changed")
                context=json.loads(row["conditions_json"])
                context.update({k:orig[field] for k,field in COLUMNS.items()})
                row["catalyst"]=_join(orig[field] for field in COLUMNS.values())
                row["conditions_json"]=_json(context)
                row["duplicate_group"]=_hash("experiment",row["reaction_smiles"]+"|"+row["conditions_json"])
                writer.writerow(row)
    check(sha(output)==REPAIR_SHA,"Correction differs from the audited file")


if __name__=="__main__":
    rebuild(REPAIR)
