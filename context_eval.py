"""SciFact context-packing experiment. Requires sibling reproduce.py (the BM25 runner).

python context_eval.py --data data --out context_results
The public release supplies the corpus and evidence; run without an external API.
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from collections import Counter, defaultdict

from reproduce import BM25, load_data, tokens, related_groups, percentile


# Eligibility was frozen from claim wording and labels before observing
# context-packing outcomes. Topics: human health, psychology or education,
# clinical outcomes, epidemiology, diet, biomarkers and public policy.
# No pathogen or organism-engineering task. This is a purposive sampling frame.
PILOT_FRAME = (
    13, 36, 51, 53, 113, 137, 141, 179, 208, 213, 239, 261, 338, 343, 384, 386,
    399, 501, 513, 514, 516, 517, 535, 539, 589, 593, 597, 598, 623, 641, 644,
    649, 674, 770, 870, 873, 882, 921, 960, 1086, 1099, 1100, 1104, 1140,
    1144, 1266, 1270, 1282, 1370, 1379,
)
SEED = 20261205
MAX_WORDS = 55
SLOTS = 3
METHODS = ("lead", "ranked")
FLAGS = ("top1", "any_id", "complete_id", "any_full", "complete_full")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def label(claim):
    labels = {r["label"] for rs in claim["evidence"].values() for r in rs}
    if not labels:
        return "INSUFFICIENT"
    if len(labels) != 1:
        return "MIXED"
    return next(iter(labels))


def pilot_list(claims):
    rng = random.Random(SEED)
    pool = defaultdict(list)
    for c in claims:
        if c["id"] in PILOT_FRAME:
            pool[label(c)].append(c["id"])
    selected = []
    for stance in ("SUPPORT", "CONTRADICT", "INSUFFICIENT"):
        selected.extend(rng.sample(sorted(pool[stance]), 10))
    rng.shuffle(selected)
    return selected, {k: len(v) for k, v in pool.items()}


def make_packets(destination, claims, selected, traces, docs):
    destination.mkdir(parents=True, exist_ok=True)
    packets = [[] for _ in range(4)]
    key = []
    rng = random.Random(SEED + 1)
    opaque_ids = list(range(10000, 99999))
    rng.shuffle(opaque_ids)
    for half in range(2):
        initial_method = [0] * 8 + [1] * 7
        rng.shuffle(initial_method)
        for offset, claim_id in enumerate(selected[15 * half:15 * (half + 1)]):
            c, t = claims[claim_id], traces[claim_id]
            for side in range(2):
                method = METHODS[initial_method[offset] ^ side]
                packet = 2 * half + side
                task_id = "Q" + str(opaque_ids.pop())
                d = docs[t["top_doc"]]
                ids = t[method]["sentences"]
                texts = {letter:" ".join(d["abstract"][j].split()[:MAX_WORDS])
                         for letter, j in zip("ABC", ids)}
                packets[packet].append(dict(id=task_id, claim=c["claim"], passages=texts))
                refs = {letter: j for letter, j in zip("ABC", ids)}
                key.append(dict(id=task_id, packet=packet+1, claim_id=claim_id,
                                method=method, label=label(c), doc=t["top_doc"],
                                passage_ids=refs, full_sentence_ids=t[method]["full_sentences"],
                                gold=c["evidence"]))
    for num, packet in enumerate(packets, 1):
        rng.shuffle(packet)
        assert len(packet) == 15
        save(destination / f"packet{num}.json", packet)
    save(destination.parent / "pilot_key.json", key)


def context_outcome(selected, abstract, gold_sets):
    intact = [i for i in selected if len(abstract[i].split()) <= MAX_WORDS]
    def flags(ids):
        present = set(ids)
        return (any(present & target for target in gold_sets),
                any(target <= present for target in gold_sets))
    any_id, complete_id = flags(selected)
    any_full, complete_full = flags(intact)
    return dict(sentences=selected, full_sentences=intact,
                words=sum(min(len(abstract[i].split()), MAX_WORDS) for i in selected),
                top1=bool(gold_sets), any_id=any_id, complete_id=complete_id,
                any_full=any_full, complete_full=complete_full)


def matched_words(lead, ranked, abstract, gold_sets):
    """Equalize each display slot by clipping both texts to its shorter length."""
    words = [len(s.split()) for s in abstract]
    caps = [min(MAX_WORDS,words[a],words[b]) for a,b in zip(lead,ranked)]
    result = {"words":sum(caps), "slot_caps":caps}
    for method, indices in zip(METHODS, (lead,ranked)):
        whole = {i for i,cap in zip(indices,caps) if words[i] <= cap}
        result[method] = any(target <= whole for target in gold_sets)
    return result


def intervals(rows, clusters):
    rng = random.Random(2026)
    deltas = {k:[sum(int(rows[i]["ranked"][k])-int(rows[i]["lead"][k]) for i in group)
                 for group in clusters] for k in FLAGS}
    sizes = [len(group) for group in clusters]
    samples = {k:[] for k in FLAGS}
    for _ in range(10000):
        draw = rng.choices(range(len(clusters)), k=len(clusters))
        n = sum(sizes[i] for i in draw)
        for k in FLAGS:
            samples[k].append(sum(deltas[k][i] for i in draw)/n)
    for k in FLAGS:
        samples[k].sort()
        samples[k] = [percentile(samples[k], p) for p in (0.025, 0.975)]
    return samples


def regression_checks(traces, key, docs, claim_by_id):
    """Fail on budget, provenance, selection, blinding or reference-output regressions."""
    assert len(traces) == len(claim_by_id) == 300
    assert len({r["claim_id"] for r in traces}) == 300
    assert len(key) == 60 and len({r["id"] for r in key}) == 60
    for number in range(1, 5):
        packet = [r for r in key if r["packet"] == number]
        assert len({r["claim_id"] for r in packet}) == len(packet) == 15
    for claim_id in {r["claim_id"] for r in key}:
        pair = [r for r in key if r["claim_id"] == claim_id]
        assert {r["method"] for r in pair} == set(METHODS)
        assert len({r["packet"] for r in pair}) == 2
    for t in traces:
        a = docs[t["top_doc"]]["abstract"]
        for method in METHODS:
            record = t[method]
            ids = record["sentences"]
            assert ids == sorted(set(ids)) and len(ids) == min(SLOTS, len(a))
            assert all(0 <= i < len(a) for i in ids)
            assert record["words"] <= SLOTS*MAX_WORDS
            assert not record["complete_full"] or record["any_full"] and record["complete_id"]
            assert not record["any_id"] or record["top1"]
        assert t["lead"]["sentences"] == list(range(min(SLOTS, len(a))))
    # Published-table regression fixtures for the hash-pinned public SciFact release.
    labeled = [r for r in traces if r["gold_ids"]]
    for method, expected in (("lead", [133,31,28,29,26]), ("ranked", [133,115,113,109,107])):
        observed = [sum(r[method][k] for r in labeled) for k in FLAGS]
        assert observed == expected, (method, observed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("context_results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data)
    start = time.perf_counter()
    docs = sorted(data["corpus.jsonl"], key=lambda d: d["doc_id"])
    claims = data["claims_dev.jsonl"]
    selected, frame_counts = pilot_list(claims)
    doc_index = BM25([tokens(doc["title"] + " " + " ".join(doc["abstract"])) for doc in docs])
    all_sentences = []
    offsets = []
    for d in docs:
        offsets.append(len(all_sentences))
        all_sentences.extend(tokens(s) for s in d["abstract"])
    sentence_index = BM25(all_sentences)
    traces = []
    for c in claims:
        query = tuple(dict.fromkeys(tokens(c["claim"])))
        scores = doc_index.score(query)
        i = max(range(len(docs)), key=scores.__getitem__)
        doc = docs[i]
        abstract = doc["abstract"]
        ss = sentence_index.score(query)
        sentence_scores = ss[offsets[i]:offsets[i]+len(abstract)]
        lead = list(range(min(SLOTS, len(abstract))))
        ranked = sorted(sorted(range(len(abstract)), key=sentence_scores.__getitem__, reverse=True)[:SLOTS])
        gold = [set(r["sentences"]) for r in c["evidence"].get(str(doc["doc_id"]), []) if r["sentences"]]
        traces.append(dict(claim_id=c["id"], label=label(c), top_doc=doc["doc_id"],
                           gold_ids=sorted(int(x) for x,g in c["evidence"].items() if g),
                           lead=context_outcome(lead, abstract, gold),
                           ranked=context_outcome(ranked, abstract, gold),
                           matched=matched_words(lead,ranked,abstract,gold)))
    save(args.out / "context_traces.json", traces)
    claim_by_id = {c["id"]:c for c in claims}
    doc_by_id = {d["doc_id"]:d for d in docs}
    make_packets(args.out / "blind", claim_by_id, selected,
                 {r["claim_id"]:r for r in traces}, doc_by_id)
    key = json.loads((args.out/"pilot_key.json").read_text(encoding="utf-8"))
    regression_checks(traces, key, doc_by_id, claim_by_id)
    eligible = [r for r in traces if r["gold_ids"]]
    groups = related_groups(eligible)
    models = {m:{k:sum(r[m][k] for r in eligible) for k in FLAGS} for m in METHODS}
    counts = {}
    for k in FLAGS:
        win = sum(r["ranked"][k] and not r["lead"][k] for r in eligible)
        loss = sum(r["lead"][k] and not r["ranked"][k] for r in eligible)
        counts[k] = dict(win=win, tie=len(eligible)-win-loss, loss=loss)
    matched = [r["matched"] for r in eligible]
    matched_summary = {m:sum(x[m] for x in matched) for m in METHODS}
    matched_summary.update(
        gain=sum(x["ranked"] and not x["lead"] for x in matched),
        loss=sum(x["lead"] and not x["ranked"] for x in matched),
        words_per_arm_all=sum(r["matched"]["words"] for r in traces),
        words_per_arm_annotated=sum(x["words"] for x in matched))
    summary = dict(corpus=len(docs), sentence_count=len(all_sentences), dev=len(traces),
                   annotated=len(eligible), no_annotation=len(traces)-len(eligible),
                   clusters=len(groups), pilot_frame_counts=frame_counts,
                   document_macro_recall1=statistics.mean(r["lead"]["top1"]/len(r["gold_ids"])
                                                          for r in eligible),
                   frozen_sample_ids=selected, counts=models, changes=counts,
                   matched_word_sensitivity=matched_summary,
                   cluster_ci95=intervals(eligible, groups),
                   costs={m:dict(mean_words=statistics.mean(r[m]["words"] for r in traces),
                                 max_words=max(r[m]["words"] for r in traces),
                                 total_slots=sum(len(r[m]["sentences"]) for r in traces),
                                 truncated_slots=sum(len(r[m]["sentences"])-len(r[m]["full_sentences"])
                                                     for r in traces)) for m in METHODS},
                   elapsed_s=time.perf_counter()-start)
    save(args.out / "context_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
