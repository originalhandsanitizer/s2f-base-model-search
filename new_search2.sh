#!/bin/bash
# Rerun (2026-12-22): make one step-1 search folder, s2f/searches2/<variant>__<dataset>/, from template2 (fixed evaluator,
# downstream tests, background windows, profile output). Nothing is confirmed and nothing is started here.
# variant = scbasset | aitac (count only) | chrombpnet | cherimoya | dreamrnn | capy (profile, as published) |
#           cherimoya_count (control without the profile output) | open (line B: everything open, starts with a profile output)
# No limit on parameters and none on training time (the person, 2026-12-22). 500 evaluations, 70 US$ of agent calls, Sonnet.
# usage: [EVALS=500] [DOLLARS=70] new_search2.sh <variant> <dataset>
set -euo pipefail
R=/grid/koo/home/yuewu/evo_search; E=$R/venv/bin/evoloop; S=$R/s2f; PY=/grid/koo/home/yuewu/cherimoya_work/venv/bin/python
V=$1; DS=$2; EVALS=${EVALS:-500}
declare -A N=([HumanBrainDev]=59 [EncodeHumanAtlas]=91 [Zhang2021Cell72]=95 [HumanBodyDev]=157)
declare -A W=([HumanBrainDev]=1.5 [EncodeHumanAtlas]=1.0 [Zhang2021Cell72]=1.0 [HumanBodyDev]=1.8)       # data/<D>.profile.stats.json, count_loss_weight
declare -A EX=([HumanBrainDev]='{"train": 146200, "valid": 23598, "test": 24290}' [EncodeHumanAtlas]='{"train": 144649, "valid": 23619, "test": 24293}' [Zhang2021Cell72]='{"train": 145989, "valid": 24173, "test": 23612}' [HumanBodyDev]='{"train": 145729, "valid": 23760, "test": 25878}')
declare -A ACC=([HumanBrainDev]="" [EncodeHumanAtlas]="" [Zhang2021Cell72]="GSE184462" [HumanBodyDev]="")   # empty: not filled by guessing; the person gives it
declare -A ABOUT=([HumanBrainDev]="human developing cortex, cell type x developmental stage" [EncodeHumanAtlas]="adult human tissues, cell type x organ" [Zhang2021Cell72]="adult human tissues, cell type; the 72 samples with public fragments" [HumanBodyDev]="human fetal organs, cell type x organ")
declare -A NAME=([scbasset]="scBasset (1,344 bp, 4.5 M parameters)" [chrombpnet]="ChromBPNet without its bias model (2,114 bp, 6.4 M parameters)" [cherimoya]="Cherimoya (2,114 bp, 0.6 M parameters)" [cherimoya_count]="Cherimoya (2,114 bp, 0.6 M parameters) without its profile output" [aitac]="AI-TAC (251 bp, 3.0 M parameters)" [dreamrnn]="DREAM-RNN (2,114 bp, 4.1 M parameters)" [capy]="the CAPY Y-net (2,114 bp, 8.7 M parameters)" [open]="open")
M=${V%_count}; case $V in chrombpnet|cherimoya|dreamrnn|capy|open) P=profile;; *) P="";; esac
D=$S/searches2/${V}__$DS; [ -e $D ] && { echo "exists, left alone: $D"; exit 0; }
mkdir -p $D/base $D/adapter && cp $S/template2/adapter/{run,evaluate,check,evojob}.py $D/adapter/ && cp $S/template2/site.yaml $D/
if [ -n "$P" ]; then $PY $S/make_model.py $M ${N[$DS]} $D/base/model.py profile && $PY $S/make_recipe.py $M $D/base/recipe.py profile ${W[$DS]}
else $PY $S/make_model.py $M ${N[$DS]} $D/base/model.py && $PY $S/make_recipe.py $M $D/base/recipe.py; fi
T=$([ $V = open ] && echo task_B.md || echo task_A.md)
sed -e "s/__S__/${N[$DS]}/g" -e "s/__DATASET__/$DS/g" -e "s/__ABOUT__/${ABOUT[$DS]}/g" -e "s/__MODEL__/${NAME[$V]}/g" -e "s|__CARRY__||" $S/template2/$T > $D/task.md
VARS="{\"S2F_DATA\": \"$DS\"}"
if [ $V = open ]; then ROLES='{}'; SKILL=model-performance
  GOAL="Design a sequence-to-function model (trained from scratch) and its training for $DS: DNA in, accessibility of ${N[$DS]} cell states out. Higher deviation r on the validation fold is better. The project is developing a light-weight model: of two designs with about the same score, the smaller and faster one is the better one."
else ROLES='{"backbone": "fixed"}'; SKILL=model-training-recipe
  GOAL="Find the best training recipe for ${NAME[$V]} on $DS with the backbone architecture unchanged, so that the comparison between base models is made with every model at its own best training. Higher deviation r on the validation fold is better. The project is developing a light-weight model: of two designs with about the same score, the smaller and faster one is the better one."
fi
OUTP="log1p(scaled insertion count in the 500-bp peak) per cell state, (${N[$DS]},)"; [ -n "$P" ] && OUTP="$OUTP; profile logits over the central 1,000 bp per cell state, (${N[$DS]}, 1000)"
$E init $D > $D/init.log 2>&1 || true
A=(--answer "objective.goal=$GOAL" --answer objective.direction=maximize --answer objective.metric=validation_deviation_r
  --answer run.type=explore_then_exploit --answer run.skill=$SKILL
  --answer budget.evaluations=$EVALS --answer evaluation.allowance=172800 --answer evaluation.allowance_unit=seconds
  --answer baseline.mode=train --answer compute.gpus=1 --answer budget.model_dollars=${DOLLARS:-70} --answer agents.backend=claude_code --answer agents.default_model=claude-sonnet-5-5
  --answer "evaluation.variables=$VARS" --answer 'evaluation.quick_check=python adapter/check.py'
  --answer space.preset=architecture_and_recipe --answer "space.roles=$ROLES" --answer space.settings=open --answer 'limits={}'
  --answer 'evaluation.metrics={"validation_deviation_r": "the score: prediction and target (states x peaks, 10,000 fixed validation-fold peaks), each minus its peak means and then its state means; one Pearson r over all entries", "validation_cross_peak_r": "Pearson across the 10,000 validation-fold peaks within a state, mean over states", "training_deviation_r": "deviation r on 2,000 training peaks", "training_cross_peak_r": "cross-peak r on 2,000 training peaks", "validation_count_r2_peaks_and_background": "R2 of the predicted log1p count over the scored peaks and as many validation-fold background windows, per state, mean over states", "training_minutes": "wall-clock minutes of training"}'
  --answer "data.name=$DS snATAC-seq pseudobulks, ${N[$DS]} training cell states (${ABOUT[$DS]})"
  --answer 'data.splits=DNA: AlphaGenome FOLD_0 (fold2-7 train, fold0 validation, fold1 test). Cell states: training states only; the held-out validation and test states are not loaded.'
  --answer 'data.preprocessing=per state: raw insertion counts in a 500-bp peak, times (median training depth / state depth), log1p; profile: insertions per base in the central 1,000 bp; one GC-matched non-peak window per peak. Code: s2f/prep_data.py, prep_profile.py, prep_background.py. Repository: https://github.com/originalhandsanitizer/s2f-base-model-search (tag rerun-2026-12)'
  --answer data.fraction=1 --answer harness.autonomy=harnessed --answer evaluation.screen_keep=1
  --answer compute.scheduler=slurm --answer compute.allocation=per_design --answer audit.reviews=end
  --answer compute.cpus_per_job=8 --answer compute.mem_gb=96
  --answer 'depositor.name=Yue Wu' --answer depositor.orcid=0009-0001-5769-044X --answer 'depositor.lab=Peter Koo lab' --answer 'depositor.institution=Cold Spring Harbor Laboratory')
[ -n "${ACC[$DS]}" ] && A+=(--answer "data.accession=${ACC[$DS]}")
$E brief $D "${A[@]}" > $D/brief_answers.log 2>&1 || { tail -8 $D/brief_answers.log; exit 1; }
# fields this evoloop version may not know; tried one by one, failures are listed and do not stop the script
for kv in 'data.input=one-hot DNA, (4, in_len), centred on the peak' "data.output=$OUTP" "data.examples=${EX[$DS]}"; do
  $E brief $D --answer "$kv" >> $D/brief_answers_extra.log 2>&1 || echo "not accepted by this evoloop: ${kv%%=*}"; done
echo "made $D: $(tail -1 $D/brief_answers.log)"
