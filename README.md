# Sentence Selection for Scientific Claim Verification

A scoped Track D project inspired by the D10 component-ablation and regression
suite brief. Inputs are claim text and a public SciFact corpus snapshot. Outputs
are (i) evidence windows with source sentence positions, (ii) reader decisions
with citations and (iii) automatically scored paired comparisons.

## Replay the experiment

The experiment uses the Python standard library and was tested with Python 3.13.14.
Run the following commands from the repository root.

    python context_eval.py --data data --out regression
    python score_reader.py
    python inspect_case.py 501
    python inspect_case.py 141
    python inspect_case.py 539

The display in inspect_case.py numbers sentences from 1 as in the paper. Raw source indices start at 0.

The first script uses a pinned public release. Without a network connection,
provide the original corpus.jsonl, claims_train.jsonl and claims_dev.jsonl
under data/. See https://github.com/allenai/scifact and DATA_CARD.md for
attribution, hashes, sampling and corpus details. The release and data checks
are in reproduce.py, also used for the earlier title-weight experiment.
The main results can be reproduced without rerunning that earlier experiment.

## Check outputs

regression/context_summary.json holds corpus coverage, word budgets and the
paired cluster bootstrap. regression/context_traces.json restores every
selected source sentence ID for all 300 claims, with clipping information.
regression/blind/packet1.json through packet4.json are the exact reader inputs.
regression/pilot_key.json is evaluator-only. reader_results/summary.json and
reader_results/scored_items.json replay the 60 archived answers. The raw
predictions contain only opaque ID, verdict and local citation letters.
The recorded readers used four fresh OpenAI Codex (GPT-6 family) sessions,
each given one 15-item packet and reader_prompt.txt with no gold annotation.

To evaluate a fresh model, start four independent sessions with the instructions
and one packet each. Concatenate the four JSON response arrays into one list in
new_predictions.json. Use python score_reader.py --predictions new_predictions.json
--out new_results on one line. Record your model identifier and settings.
The frozen replay is exact; fresh model calls can return different decisions.

Expected corpus-level complete rationale sets by ID: 28/188 opening, 113/188 ranked.
Complete intact rationale sets at exactly equal words per displayed slot: 17/188
and 54/188. Expected pilot grounded verdicts: 8/30 and 13/30. These include
correct abstentions on NOINFO. See individual distinctions in the paper.

This course project was prepared for CUHK-Shenzhen NLP, Fall 2026.
