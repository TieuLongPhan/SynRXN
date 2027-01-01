"""Link each evaluation to its release files, dependent tables and recorded use terms."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from report import HERE, embedded, planned

REVIEW = HERE.parent/"review"
sys.path.insert(0, str(REVIEW))
from verify import registry, snapshot, RELEASE
from evidence import require, sha

BOOK = REVIEW/"SynRXN-2.0.0-scope.xlsx"
RELATED = {
    "9 + 58":[9,58], "29 + 53–56":[29,53,54,55,56], "13 + 14":[13,14],
    "32 + 33 + 34":[32,33], "61 + 63–65":[61,63,64,65], "81 + 82 + 88":[81,82,88],
    "51, 52, 69":[51,52],
}


def dependencies(expanded=False):
    related = dict(RELATED)
    if expanded:
        related.update({"51, 52, 69":[51,52,69], "21 + 30":[30],
                        "73/74, 76/77, 78/79":[73,74,76,77,78,79]})
    with ZipFile(BOOK) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        sheet, = [s for s in workbook.findall(".//{*}sheet") if s.attrib["name"]=="Shared records"]
        require(sheet.attrib["sheetId"]=="5", "Changed workbook layout")
        xml = ET.fromstring(book.read("xl/worksheets/sheet5.xml"))
        rows = [["".join(c.itertext()) for c in r] for r in xml.findall(".//{*}row")]
    out = []
    for row in rows:
        if row and row[0] in related:
            ids,name,overlap,treatment = row
            tables = related[ids]
            out.append(dict(tables=tables,workbook_label=ids,description=name,
                            recorded_overlap=overlap,workbook_guidance=treatment))
    require(len(out)==len(related) and {x["workbook_label"] for x in out}==related.keys(),
            "Missing dependency")
    return out


def create(verify_files,expanded=False):
    scope = planned()
    if expanded:
        scope.update(json.loads((HERE/"extension/pilot.json").read_text()))
    tables = defaultdict(list)
    for task in embedded("tasks"):
        if task["id"] in scope:
            for n in task["tables"]:
                tables[n].append(task["id"])
    require(len(tables)==(62 if expanded else 40) and {v for a in tables.values() for v in a}==scope.keys(), "Changed scope")
    data = snapshot()["tables"]
    registered = registry()[0]
    records = []
    for n,ids in sorted(tables.items()):
        table = data[n-1]
        require(n==table["number"], "Changed table order")
        meta = registered[table["id"]]
        if verify_files:
            for file in meta["files"]:
                path = RELEASE/file["path"]
                require(path.stat().st_size==file["bytes"] and sha(path)==file["sha256"],
                        "Release file changed "+str(n))
        records.append(dict(number=n,table=table["id"],name=table["title"],evaluations=ids,
                            source_review_group=table["group"],source_note=table["note"],
                            references=table["sources"],files=meta["files"],
                            **{k:meta[k] for k in ("license_expression","commercial_use_allowed",
                                                   "license_obligations")}))
    return dict(release="1.5.0", task_plan_sha256=sha(REVIEW/"tasks.html"),
                protocol_sha256=sha(HERE.parents[1]/"Data/metadata/reconstruction/study_protocol.json"),
                workbook_sha256=sha(BOOK),registry_sha256=sha(RELEASE/"tables.json"),
                scope="Separate fits unless specified. Validation tables 63–65 reuse table 61 training. "
                      "Table 29 uses the campaign measurements on 53–56. Counts are not independent studies.",
                terms="Recorded in the release registry. No additional redistribution rights are inferred.",
                shared_records=dependencies(expanded),tables=records)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--files",action="store_true")
    parser.add_argument("--expanded",action="store_true",help="Use all 93 approved evaluations")
    args = parser.parse_args()
    data = create(args.files or args.write,args.expanded)
    target = HERE/("all-sources.json" if args.expanded else "sources.json")
    if args.write:
        target.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    require(data==json.loads(target.read_text()),"Source manifest changed")
    print(f"PASS · {len(data['tables'])} tables and {len(data['shared_records'])} documented dependency groups",
          "with file digests" if args.write or args.files else "")
    print("Registry marks commercial use false for", [r["number"] for r in data["tables"]
                                                       if r["commercial_use_allowed"] is False])
