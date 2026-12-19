import csv, itertools, gzip, sys, json
from pathlib import Path

src = Path(sys.argv[1])
shift = "--shift" in sys.argv
for filename in ["train"] if shift else ["train", "test"]:
    with (
        gzip.open(src / (filename + ".csv.gz"), "rt", encoding="utf-8-sig", newline="") as f,
        open(("d3" if shift else filename) + "_titles.jsonl", "w", encoding="utf8") as out,
    ):
        rows = csv.reader(f)
        next(rows)
        for sid, block in itertools.groupby(rows, key=lambda x: x[0]):
            data = list(block)
            if int(data[0][2]) == 3 if shift else int(data[0][2]) >= 4:
                print(json.dumps([row[9] for row in data], ensure_ascii=False), file=out)
    print(filename, "ok")
