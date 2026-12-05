"""Score recorded reader decisions against the generated masked-packet key."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("SUPPORT", "CONTRADICT", "INSUFFICIENT")
METHODS = ("lead", "ranked")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def evaluate(row, response):
    label = response["label"]
    refs = response["cites"]
    slots = row["passage_ids"]
    if (label not in LABELS or not isinstance(refs, list) or
        len(set(refs)) != len(refs) or not set(refs).issubset(slots) or
        (label == "INSUFFICIENT") != (len(refs) == 0)):
        raise ValueError(f"Invalid response to {row['id']}")
    cited = {slots[x] for x in refs}
    intact = cited.intersection(row["full_sentence_ids"])
    gold = row["gold"].get(str(row["doc"]), [])
    matched_sets = [set(g["sentences"]) for g in gold if g["label"] == label]
    correct = label == row["label"]
    abstain = label == "INSUFFICIENT"
    matches = any(s.issubset(cited) for s in matched_sets)
    full_matches = any(s.issubset(intact) for s in matched_sets)
    available = any(set(g["sentences"]).issubset(slots.values())
                    for g in gold if g["label"] == row["label"])
    return dict(claim_id=row["claim_id"], method=row["method"], packet=row["packet"],
                actual=row["label"], prediction=label, cites=refs, sentence_ids=sorted(cited),
                correct=int(correct), grounded=int(correct and (abstain or matches)),
                grounded_intact=int(correct and (abstain or full_matches)),
                full_set_available=int(available), abstained=int(abstain))


def summarize(rows):
    counts = Counter((r["actual"], r["prediction"]) for r in rows)
    f1 = []
    for label in LABELS:
        tp = counts[label, label]
        predicted = sum(counts[a, label] for a in LABELS)
        actual = sum(counts[label, b] for b in LABELS)
        f1.append(2*tp / (actual+predicted) if actual+predicted else 0)
    result = {k: sum(r[k] for r in rows) for k in
              ("correct", "grounded", "grounded_intact", "abstained")}
    result["macro_f1"] = sum(f1)/len(f1)
    result["confusion"] = [[counts[a,b] for b in LABELS] for a in LABELS]
    result["grounded_by_class"] = {
        label: sum(r["grounded"] for r in rows if r["actual"] == label) for label in LABELS}
    result["full_set_available_on_answerable"] = sum(r["full_set_available"] for r in rows)
    return result


def quantile(values, p):
    i = (len(values)-1)*p
    a = int(i)
    b = min(a+1, len(values)-1)
    return values[a]+(i-a)*(values[b]-values[a])


def paired(rows, name):
    by_claim = defaultdict(dict)
    for row in rows:
        by_claim[row["claim_id"]][row["method"]] = row
    strata = defaultdict(list)
    change = Counter()
    for pair in by_claim.values():
        left, right = (pair[k] for k in METHODS)
        if left["actual"] != right["actual"] or left["packet"] == right["packet"]:
            raise ValueError("Pair has inconsistent labels or appears twice in one reader batch")
        delta = right[name]-left[name]
        strata[left["actual"]].append(delta)
        change[delta] += 1
    rng = random.Random(20261205)
    draws = []
    for _ in range(10000):
        total = sum(sum(rng.choices(v, k=len(v))) for v in strata.values())
        draws.append(total/len(by_claim))
    draws.sort()
    return dict(gains=change[1], same=change[0], losses=change[-1],
                difference=(change[1]-change[-1])/len(by_claim),
                stratified_ci95=[quantile(draws, .025),quantile(draws, .975)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, default=Path("regression/pilot_key.json"))
    parser.add_argument("--predictions", type=Path, default=Path("reader_predictions.json"))
    parser.add_argument("--out", type=Path, default=Path("reader_results"))
    args = parser.parse_args()
    key, predictions = read(args.key), read(args.predictions)
    by_id = {r["id"]:r for r in predictions}
    if len(by_id) != len(predictions) or len(key) != 60 or {r["id"] for r in key} != set(by_id):
        raise ValueError("Need one response for every masked item")
    rows = [evaluate(k, by_id[k["id"]]) for k in key]
    result = {m: summarize([r for r in rows if r["method"]==m]) for m in METHODS}
    result["paired"] = {k:paired(rows,k) for k in ("correct","grounded","grounded_intact")}
    args.out.mkdir(exist_ok=True,parents=True)
    for name, data in [("summary.json", result), ("scored_items.json", rows)]:
        (args.out/name).write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
