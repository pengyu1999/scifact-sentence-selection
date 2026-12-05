"""Reproduce the two-field SciFact retrieval experiment with the Python standard library.

Usage: python reproduce.py [--data data] [--out results]
Supply a directory with the three original SciFact JSONL files, or let this
program download the official release. No packages, model weights or GPU needed.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import random
import re
import statistics
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


URL = ("https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
       "?versionId=8LiW3OUBLBvhehDzrRdGD1ibIaXL.6PQ")
ARCHIVE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
BLOBS = {
    "corpus.jsonl": "231d05808c1006cf3794741061d22b61de3d60a4",
    "claims_train.jsonl": "271f53d2728ba7a0889ef0c81c2ff3ca3c3d4059",
    "claims_dev.jsonl": "220759d53746a31bf1de4a6197450f831b8c8147",
}
WEIGHTS = (0, 0.5, 1, 2, 4)
METRICS = ("rr10", "recall5", "recall10", "hit1")
K1, B = 1.2, 0.75
RESAMPLES, SEED = 10000, 2026
TOKEN = re.compile(r"[a-z0-9]+")


def load_data(folder):
    folder.mkdir(exist_ok=True, parents=True)
    if any(not (folder / name).exists() for name in BLOBS):
        with urllib.request.urlopen(URL, timeout=75) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("SciFact archive differs from the documented release")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for name in BLOBS:
                (folder / name).write_bytes(archive.extractfile("data/" + name).read())
    sets = {}
    for name, expected in BLOBS.items():
        content = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        blob = b"blob " + str(len(content)).encode() + b"\0" + content
        if hashlib.sha1(blob).hexdigest() != expected:
            raise ValueError("Incorrect bytes for " + name)
        sets[name] = [json.loads(line) for line in content.splitlines()]
    return sets


def tokens(text):
    return TOKEN.findall(text.lower())


class BM25:
    """Precompute per-field BM25 term scores in an inverted index."""

    def __init__(self, tokenized_docs):
        self.size = len(tokenized_docs)
        self.average_length = statistics.mean(map(len, tokenized_docs))
        self.postings = defaultdict(list)
        for i, document in enumerate(tokenized_docs):
            length_term = K1 * (1 - B + B * len(document) / self.average_length)
            for term, count in Counter(document).items():
                value = count * (K1 + 1) / (count + length_term)
                self.postings[term].append((i, value))
        for term, postings in self.postings.items():
            df = len(postings)
            idf = math.log1p((self.size - df + 0.5) / (df + 0.5))
            self.postings[term] = [(i, value * idf) for i, value in postings]

    def score(self, words):
        scores = [0.0] * self.size
        for word in words:
            for index, value in self.postings.get(word, ()):
                scores[index] += value
        return scores


def measure(ranks):
    return {
        "rr10": 1 / ranks[0] if ranks[0] <= 10 else 0.0,
        "recall5": sum(rank <= 5 for rank in ranks) / len(ranks),
        "recall10": sum(rank <= 10 for rank in ranks) / len(ranks),
        "hit1": int(ranks[0] == 1),
    }


def evaluate(claims, documents, full, title, weights):
    id_to_index = {doc["doc_id"]: i for i, doc in enumerate(documents)}
    output = {weight: [] for weight in weights}
    for claim in claims:
        gold_ids = sorted(int(k) for k, v in claim["evidence"].items() if v)
        if not gold_ids:
            continue
        query = tuple(dict.fromkeys(tokens(claim["claim"])))
        base = full.score(query)
        titles = title.score(query)
        for weight in weights:
            combined = [x + weight * y for x, y in zip(base, titles)]
            # Stable sort: corpus is already sorted by integer document ID.
            order = sorted(range(len(base)), key=combined.__getitem__, reverse=True)
            inverse = {i: rank for rank, i in enumerate(order, 1)}
            gold_ranks = [inverse[id_to_index[d]] for d in gold_ids]
            scores = measure(sorted(gold_ranks))
            output[weight].append(dict(
                claim_id=claim["id"], claim=claim["claim"], gold_ids=gold_ids,
                gold_ranks=gold_ranks, best_rank=min(gold_ranks),
                first_id=documents[order[0]]["doc_id"], **scores,
            ))
    return output


def summarize(rows):
    return {metric: statistics.mean(r[metric] for r in rows) for metric in METRICS}


def related_groups(rows):
    """Connected components of the claim--gold document bipartite graph."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for doc_id in row["gold_ids"]:
            if doc_id in seen:
                parent[root(i)] = root(seen[doc_id])
            seen[doc_id] = i
    clusters = defaultdict(list)
    for i in range(len(rows)):
        clusters[root(i)].append(i)
    return list(clusters.values())


def percentile(values, p):
    pos = p * (len(values) - 1)
    low = math.floor(pos)
    frac = pos - low
    return values[low] * (1 - frac) + values[math.ceil(pos)] * frac


def paired_intervals(before, after, groups):
    """Resample clusters keeping all their claims. Means are claim-weighted."""
    rng = random.Random(SEED)
    values = {key: [] for key in METRICS}
    sizes = [len(group) for group in groups]
    deltas = {
        key: [sum(after[i][key] - before[i][key] for i in group) for group in groups]
        for key in METRICS
    }
    for _ in range(RESAMPLES):
        draw = rng.choices(range(len(groups)), k=len(groups))
        n = sum(sizes[i] for i in draw)
        for key in METRICS:
            values[key].append(sum(deltas[key][i] for i in draw) / n)
    for key, samples in values.items():
        samples.sort()
        values[key] = [percentile(samples, 0.025), percentile(samples, 0.975)]
    return values


def write_summary(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = load_data(args.data)
    start = time.perf_counter()
    docs = sorted(data["corpus.jsonl"], key=lambda d: d["doc_id"])
    train, dev = data["claims_train.jsonl"], data["claims_dev.jsonl"]
    if len(docs) != len({d["doc_id"] for d in docs}):
        raise ValueError("Duplicate corpus identifier")
    titles = [tokens(d["title"]) for d in docs]
    full = BM25([t + tokens(" ".join(d["abstract"])) for t, d in zip(titles, docs)])
    title = BM25(titles)
    fit = evaluate(train, docs, full, title, WEIGHTS)
    tuning = {weight: summarize(rows)["rr10"] for weight, rows in fit.items()}
    # The grid is ascending, so max selects the smallest maximizing weight on ties.
    full_grid_choice = max(WEIGHTS, key=tuning.__getitem__)
    # Compare the strongest positive training candidate to baseline, even when
    # the unrestricted selector returns the baseline itself.
    positive_weight = max((w for w in WEIGHTS if w > 0), key=tuning.__getitem__)
    tested = evaluate(dev, docs, full, title, (0, positive_weight))
    baseline, selected = tested[0], tested[positive_weight]
    groups = related_groups(baseline)
    query_intervals = paired_intervals(baseline, selected, [[i] for i in range(len(baseline))])
    group_intervals = paired_intervals(baseline, selected, groups)
    train_ids = {d for r in fit[0] for d in r["gold_ids"]}
    dev_ids = {d for r in baseline for d in r["gold_ids"]}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "dev_ranks.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(("claim_id", "claim", "gold_ids", "seen_gold", "base_gold_ranks", "boost_gold_ranks",
                         "base_top_doc", "boost_top_doc", "base_rr10", "boost_rr10"))
        for a, b in zip(baseline, selected):
            writer.writerow([a["claim_id"], a["claim"], json.dumps(a["gold_ids"]),
                             bool(train_ids.intersection(a["gold_ids"])),
                             json.dumps(a["gold_ranks"]), json.dumps(b["gold_ranks"]),
                             a["first_id"], b["first_id"], a["rr10"], b["rr10"]])
    signs = Counter()
    changes = Counter()
    for a, b in zip(baseline, selected):
        for k in METRICS:
            signs[k, "win" if b[k] > a[k] else "loss" if b[k] < a[k] else "tie"] += 1
        changes["win" if b["best_rank"] < a["best_rank"] else
                "loss" if b["best_rank"] > a["best_rank"] else "tie"] += 1
    by_seen = {}
    for seen in (False, True):
        subset = [i for i, row in enumerate(baseline)
                  if bool(train_ids.intersection(row["gold_ids"])) == seen]
        by_seen["seen" if seen else "unseen"] = {
            "n": len(subset), "baseline_rr10": statistics.mean(baseline[i]["rr10"] for i in subset),
            "boosted_rr10": statistics.mean(selected[i]["rr10"] for i in subset),
        }
    report = dict(
        corpus_size=len(docs), avg_full_length=full.average_length,
        avg_title_length=title.average_length,
        train_total=len(train), train_labeled=len(fit[0]), train_gold_docs=len(train_ids),
        dev_total=len(dev), dev_labeled=len(baseline), dev_gold_docs=len(dev_ids),
        dev_gold_size_counts=dict(Counter(len(r["gold_ids"]) for r in baseline)),
        shared_train_dev_gold_docs=len(train_ids & dev_ids),
        dev_claims_sharing_train_gold=sum(bool(train_ids.intersection(r["gold_ids"])) for r in baseline),
        dev_clusters=len(groups), dev_cluster_size_counts=dict(Counter(map(len, groups))),
        by_train_gold_overlap=by_seen,
        tuning_mrr10=tuning, best_full_grid_weight=full_grid_choice,
        compared_positive_weight=positive_weight, baseline=summarize(baseline),
        boosted=summarize(selected), paired_ci95_claim=query_intervals,
        paired_ci95_cluster=group_intervals, metric_changes={
            k: {s: signs[k, s] for s in ("win", "tie", "loss")} for k in METRICS},
        untruncated_first_gold_rank_changes=dict(changes),
        python=platform.python_version(), architecture=platform.machine(),
        processor=platform.processor(), platform=platform.system(),
        executable_time_s=time.perf_counter()-start,
    )
    write_summary(args.out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
