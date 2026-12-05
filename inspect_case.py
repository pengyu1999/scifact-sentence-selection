"""Show a source-linked comparison. Example: python inspect_case.py 141"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("claim_id", type=int)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--suite", type=Path, default=Path("regression"))
    parser.add_argument("--reader", type=Path, default=Path("reader_results/scored_items.json"))
    args = parser.parse_args()
    def get_jsonl(name, field, value):
        with (args.data/name).open(encoding="utf-8") as f:
            return next(row for row in map(json.loads,f) if row[field] == value)
    traces = json.loads((args.suite/"context_traces.json").read_text(encoding="utf-8"))
    row = next((r for r in traces if r["claim_id"]==args.claim_id), None)
    if row is None:
        parser.error("Choose an original SciFact development claim ID.")
    claim = get_jsonl("claims_dev.jsonl","id",args.claim_id)
    doc = get_jsonl("corpus.jsonl","doc_id",row["top_doc"])
    print(f"Claim {args.claim_id}: {claim['claim']}\nTop paper {doc['doc_id']}: {doc['title']}")
    readers = (json.loads(args.reader.read_text(encoding="utf-8")) if args.reader.exists() else [])
    for method in ("lead","ranked"):
        print(f"\n{method.upper()}")
        for letter, i in zip("ABC",row[method]["sentences"]):
            words = doc["abstract"][i].split()
            print(f"  {letter} [sentence {i+1}, source index {i}] {' '.join(words[:55])}")
        if row["gold_ids"]:
            print("  Complete evidence by position:", int(row[method]["complete_id"]))
        for r in readers:
            if (r["claim_id"], r["method"]) == (args.claim_id,method):
                print(f"  Reader: {r['prediction']} {r['cites']}   Grounded: {r['grounded']}")
    print("\nGold annotation for this retrieved paper (zero-based sentence IDs):")
    print(json.dumps(claim["evidence"].get(str(row["top_doc"]),[]),indent=2))


if __name__ == "__main__":
    main()
