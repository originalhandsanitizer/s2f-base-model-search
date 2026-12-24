# Base-model search for cell-state sequence-to-function models of chromatin accessibility

Code for an agentic search (EvoLoop) over the training of small sequence-to-function (S2F) models that predict
single-cell ATAC-seq accessibility per cell state from DNA sequence. This repository is the `code_url` of the
search records deposited to CAMEO. It holds code only: no data and no trained weights.

## What is here

| Path | Content |
| --- | --- |
| `trunks.py` | The published backbones, ported from the authors' code: scBasset, AI-TAC, DREAM-RNN, ChromBPNet, Cherimoya, CAPY Y-net |
| `make_model.py`, `make_recipe.py` | Write the starting design (model and training recipe) of each search |
| `starting_designs/<model>__<dataset>/` | The starting `model.py` and `recipe.py` of every search |
| `template/adapter/run.py` | Runs one training of a design |
| `template/adapter/evaluate.py` | The fixed evaluator: scores the saved model; a search cannot edit it |
| `template/task_A.md`, `task_B.md` | The task text given to the search agent |
| `new_search2.sh`, `launch2.sh`, `noise2.py` | Create a search, start it, and measure the seed-to-seed noise of the score |
| `prep_*.py` | Build the training data (peaks, counts, profiles, background windows) |
| `downstream/` | Downstream tests: variant effects, motif response, transfer; and the scripts that build their inputs |

## Rules of the search

- The backbone of a published model is fixed. Everything else in training may change.
- DNA split: AlphaGenome FOLD_0. Training on folds 2 to 7, score on fold 0, fold 1 is held out and never used for selection.
- Score: deviation r on fold 0 (correlation of predicted and observed accessibility after removing each peak's mean over cell states).
- Every design is scored by the same evaluator from its saved weights. No ensembles at evaluation time.

## Notes

- Paths in the scripts point to the cluster the work was run on and need to be changed to run elsewhere.
- The backbones are ports of other groups' published models; credit and licences belong to the original authors
  (see the references at the top of `trunks.py`).
- Licence of the code written for this project: MIT (`LICENSE`).
- The motif test's expected cell states come from HOMER's known-motif enrichment in each cell state's specific
  training-fold peaks (`downstream/homer_enrich.py`, `motif_map_from_homer.py`, `motif_state_map_homer.tsv`).
