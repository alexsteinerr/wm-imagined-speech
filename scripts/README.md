# scripts/

Run everything from the repository root, with the PyTorch environment active. Each `run_*.sh` is a queue that skips
finished steps, logs its commands to `logs/wm/commands.log` and waits while Windows is short of memory
(`core/commit_guard.sh`).

| folder | what is in it |
|---|---|
| `core/` | training and evaluation, used by all other folders |
| `offline/` | the main results on the Kunz offline split |
| `new_days/` | the two imagined-speech days left out of fine-tuning |
| `zero_shot/` | zero-shot decoding of new days (Card T15) |
| `zero_shot_attempts/` | what else was tried on new days, and the analyses of why it did not help |

## core/

| script | what it does |
|---|---|
| `pretrain_jepa.py` | stage 1: LeJEPA pre-training, with an optional CTC phoneme anchor |
| `finetune_ctc.py` | stage 2: CTC fine-tuning with per-day input layers, layer swap and ALIGN |
| `eval_kunz_protocol.py` | PER over seeds and a paired bootstrap; test needs `--final` |
| `lm_decode.py` | word trigram LM, beam search, WER |
| `alignability.py` | alignability of the embeddings across days and behaviours |
| `zero_label.py` | the stage-1 phoneme head on imagined sentences, before any fine-tuning |
| `commit_guard.sh` | pauses a queue while Windows is short of memory |

## offline/

| queue | paper |
|---|---|
| `run_paper.sh`, `run_test_final.sh` | the main models, new-day adaptations, recurrent baseline, first test scoring |
| `run_noIS_matched.sh`, `run_noIS_anchor.sh` | transfer between behaviours (pre-training without imagined speech) |
| `run_lm_val.sh`, `run_seeds.sh`, `run_final.sh`, `run_preprint_chain.sh` | LM tuning, seeds 1-4, the final test pass, and the chain that runs them |
| `run_label_curve.sh` | fewer imagined-speech labels: 10% and 25%, three repeats |

## new_days/

| script | what it does |
|---|---|
| `newday_adapt.py` | the two left-out days: previous-day or stage-1 layer, then CTC or LeJEPA adaptation of the input layer |
| `newday_bootstrap.py`, `newday_seeds.py` | paired bootstraps on the new-day sentences, one seed or five |
| `newday_control.py` | the wrong-sentence control (references permuted within day and task); also used for the Card days |
| `run_newday_boot.sh` | the new-day paired bootstraps |

The calibration on a 50-word T12 day was run from `logs/anchor_day/run_pilot_t12.sh`.

## zero_shot/

| script | what it does |
|---|---|
| `make_card_split.py` | the Card T15 split by sentence text, with the 9 held-out days |
| `newday_align.py` | decodes a held-out day through the previous day's layer after CORAL, MMD, self-training, the temporal tie or a labelled fit |
| `newday_ens.py` | the layer ensemble, and the paired sign-flip test used everywhere |
| `newday_ensrot.py` | the sequence-level ensemble of decoders with pseudo-label rotation |
| `lm125k.py` | the larger word LM used to correct pseudo-labels on new days |
| `pseudorot_stats.py` | 2-fold cross-validation over the held-out days for the pseudo-label rotation |
| `align_stats.py`, `test_adv_norm.py` | statistics for ALIGN, and a unit test of `--adv-norm` |
| `zs_seeds.py` | layer swap with and without LeJEPA over five seeds |
| `zs_words.py` | imagined words across days |

| queue | paper |
|---|---|
| `run_zs_cross.sh` | the Card models, and imagined words across days |
| `run_zs_sent.sh` | Card zero-shot: previous-day layer, CORAL, MMD, self-training, bounds; layer swap from scratch |
| `run_swap_anchored.sh` | layer swap on the anchored LeJEPA model |
| `run_align2.sh` | ALIGN with a normalised discriminator input |
| `run_pseudorot.sh`, `run_swap5.sh` | pseudo-label rotation with a pull towards the identity; layer swap 0.5 + ALIGN, then the rotation |
| `run_zs_test.sh` | the single Card zero-shot test pass |
| `run_ensrot.sh`, `run_ensrot_test.sh` | ensembles of three decoders, validation and test (second look) |
| `run_zs_seeds.sh` | seeds 1-4 of the two layer-swap models; starts `offline/run_label_curve.sh` when done |

## zero_shot_attempts/

| script | what it does |
|---|---|
| `newday_rot.py` | rotations of LeJEPA's own layer, DSReg, recentering and Wasserstein-Procrustes |
| `newday_s1.py`, `newday_wm.py` | LeJEPA's own loss as the aligner |
| `info_rotation.py` | information about a day's rotation (Cramer-Rao bound), labelled drift, rotation-invariant test |
| `drift_stats.py` | size and PCA of the labelled drift |
| `fewrot_stats.py` | 2-fold cross-validation over the held-out days for the few-label rotation |
| `synth_lap.py`, `synth_lap_long.py` | synthetic check of the Laplace SIGReg target |

| queue | paper |
|---|---|
| `run_zs_lm.sh` | LM-corrected self-training |
| `run_oneshot.sh` | calibration with 1, 5 or all labelled sentences (Supplementary "what a new day lacks") |
| `run_xday.sh`, `run_scarce.sh` | cross-day views, and the stage-1 gate showing they did not tie the days |
| `run_lap2.sh`, `run_lap3.sh` | the Laplace SIGReg target, and the retry with a stronger SIGReg weight |
| `run_wide.sh`, `run_tie.sh` | wide layer swap, layer ensemble; temporal tie |
| `run_wm.sh` | the world-model gate |
| `run_wp.sh` | recentering and Wasserstein-Procrustes |
| `run_fewrot.sh` | rotation with 5 labelled sentences per day |
| `run_fm.sh` | frame margin |
| `run_info.sh`, `run_drift.sh` | information, decoder tolerance, the proper criterion; labelled drift |
| `run_combo.sh` | ALIGN combined with the pseudo-label rotation |
