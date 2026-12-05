# SciFact evidence-context evaluation

This course project tests one evidence-selection component of a Track D RAG pipeline, following the D10 ablation brief. Both conditions receive the same retrieved paper. They differ in which three abstract sentences they pass to a reader.

## Data and attribution

David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan, and Hannaneh Hajishirzi (2020), *Fact or Fiction: Verifying Scientific Claims*, EMNLP, DOI 10.18653/v1/2020.emnlp-main.609. Original [SciFact repository](https://github.com/allenai/scifact) and [license](https://github.com/allenai/scifact/blob/master/LICENSE.md). Claims and evidence annotations are CC BY 4.0. The authors license the S2ORC abstract corpus under ODC-By 1.0. The original project code has an Apache 2.0 license.

The reproduction script obtains the public release and checks the archive SHA-256 and the three extracted files. The input files come from the original 5,183-abstract corpus and its official claim splits. The 300 development claims include 188 with annotated supporting or contradicting evidence and 112 without an annotated evidence document. A claim can have multiple evidence documents and multiple alternative rationale sets within a document.

## Construction and traceability

Run `python context_eval.py --data data --out context_results` using the sibling `reproduce.py`. Python 3.13.14 and the standard library suffice. Offline runs can start from the three pinned corpus, training and development JSONL files in `data/`. The document ranker rounds no intermediate scores. Ties resolve to ascending numeric paper ID. The second BM25 index uses every source sentence as a document. Sentence-score ties resolve to lower source sentence index. Both context builders retain original order, clip each sentence to its first 55 whitespace-delimited words and omit paper titles from reader inputs.

The generated `context_traces.json` has one record per development claim. Paper ID and zero-based original abstract sentence indices are preserved. Join the record's claim ID to `claims_dev.jsonl`, its paper ID to `corpus.jsonl`, and its sentence indices to the abstract array. `sentences` lists selected sentences and `full_sentences` lists the subset retained without clipping. `complete_id` requires all members of any one annotated rationale set in the same returned paper. `complete_full` additionally requires that every member was retained in full. This conservative test does not assess whether a truncated sentence still conveys the evidence. Empty annotations supply no rationale target. Coverage uses the 188 evidence-annotated claims. Costs use all 300. Document hit@1 awards full credit when the top document is any gold document. Document macro-recall@1 divides that hit by the claim's number of gold documents.

## Reader pilot

A deterministic sensitivity analysis matches realized reading length. Within each A/B/C slot of the original lead/ranked pair, it clips both excerpts to the shorter observed length. The per-slot lengths match exactly. Re-evaluate complete untruncated rationale sets at these new lengths. Both arms then contain 17,801 words over all 300 queries, with 17 versus 54 successes among 188 annotated queries. This counterfactual check is separate from the unchanged reader-pilot inputs.

The 50-ID purposive sampling frame was screened using claim wording/stance before inspecting context-packing outcomes. It covers human health, psychology, education and public-policy examples. It contains 24 supporting, 12 contradicting and 14 unannotated claims. The script selects ten per class without replacement using seed 20261205. It shuffles the selected claims, divides them into two blocks of 15, randomly assigns 8 lead and 7 ranked cases within each block to its first reader, and sends complementary contexts to its second reader. The four 15-item packets each contain distinct claims. Packet order and opaque task identifiers use seed 20261206. Each reader sees the claim and excerpts lettered A–C. The separate answer key contains the method, original claim and paper IDs, slot-to-sentence mapping, intact sentence indices and gold rationales. Keep it away from the readers until their outputs are frozen.

The selected sample is balanced and purposive. Its label proportions, accuracy and cases do not estimate the prevalence or accuracy for all original development claims. Unannotated means no annotated evidence in this release. Scientific truth, complete coverage of the literature and clinical utility require separate assessment. Reader runs can vary with the model, decoding settings and service version. Report all available configuration and timing metadata when sharing reader outputs.

## Regression fixtures

The evaluation checks source index bounds, preserved order, equal slot counts, word limits, blinded packet uniqueness, allocation and frozen coverage counts for both builders. An altered source revision fails the input hashes. The resulting records and code support inspection without API access.
