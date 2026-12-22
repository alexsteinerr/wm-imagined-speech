<h1 align="center">Are World Models the Answer to Non-Stationarity<br>in Imagined-Speech Decoding?</h1>

<p align="center">
  <strong>Alex Steiner</strong><br>
  Faculty of Life Sciences and Medicine, King's College London
</p>

<p align="center">
  <a href="#data"><img alt="Data: Dryad" src="https://img.shields.io/badge/Data-Dryad-2563eb"></a>
  <a href="#installation"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white"></a>
  <a href="#installation"><img alt="PyTorch 2.11" src="https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: CC BY-NC 4.0" src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-2ea44f"></a>
</p>

<p align="center">
  <a href="#video">Video</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#data">Data</a> ·
  <a href="#pre-training">Pre-training</a> ·
  <a href="#fine-tuning">Fine-tuning</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#acknowledgements">Acknowledgements</a> ·
  <a href="#license">License</a>
</p>

---

## Video

<p align="center">
  <a href="assets/video.mp4"><img src="assets/video_poster.png" width="720" alt="Watch the two-minute video"></a><br>
  <sub>The project in two minutes. Made with Claude Code (Anthropic) and ManimGL.</sub>
</p>

## Overview

Decoders for imagined speech have few labels to learn from, and neural recordings change from day to day. Attempted,
heard and read speech share neural representations with imagined speech, so we pre-train a world model (LeJEPA with a
Samba encoder) on unlabelled intracortical recordings of all of them, and fine-tune it with CTC on imagined sentences.

- **On known days**, LeJEPA alone is worse than training from scratch. With a CTC loss on attempted speech, the phoneme
  anchor, it is better than scratch and about level with supervised pre-training.
- **On new days**, the answer to the title is no. LeJEPA learns days that are a rotation apart, but it does not choose
  the rotation a new day needs.

![Spike band power of ventral 6v for one word in four behaviours](assets/traces.png)

<p align="center"><sub>Spike band power for the word "ban" in T16: attempted, imagined, heard and read.</sub></p>

## Method

<p align="center"><img src="assets/pretraining.png" width="720" alt="Stage 1: LeJEPA with the phoneme anchor"></p>

1. **Pre-train.** Each trial is encoded in full and with spans of frames hidden. The model predicts the embedding of the
   hidden frames, and SIGReg, applied per participant and behaviour, prevents collapse. The optional phoneme anchor adds
   CTC on attempted speech.
2. **Fine-tune.** The encoder and its per-day input layers are trained with CTC on labelled imagined sentences.
3. **Decode a new day.** Its recordings go through the input layer of a previous day, with or without re-alignment.

<details>
<summary>Decoder architecture</summary>
<p align="center"><img src="assets/decoder.png" width="720" alt="Samba-CTC decoder and one Samba block"></p>
</details>

## Results

**Imagined sentences, known days.** Test error on 50-word sentences of T12, T15 and T16, mean over five fine-tuning seeds.

| Model | PER (%) ↓ | WER with LM (%) ↓ |
|:---|---:|---:|
| Recurrent baseline | 59.0 | 72.9 ± 2.4 |
| Samba, from scratch | 46.2 | 54.8 ± 4.5 |
| Supervised pre-training | 41.7 | 50.0 ± 2.2 |
| LeJEPA | 61.8 | 74.8 ± 2.8 |
| LeJEPA + phoneme anchor | **41.2** | **49.7 ± 3.6** |

The gap between the last row and supervised pre-training is within noise. All results are offline and not comparable
with closed-loop error rates.

<p align="center"><img src="assets/label_curve.png" width="480" alt="Test PER against the share of imagined-speech labels"></p>
<p align="center"><sub>Test PER with fewer imagined-speech labels, three repeats.</sub></p>

**Attempted sentences, new days.** Test PER (%) on nine held-out days of T15, decoded through the previous day's input
layer.

| System | LeJEPA + anchor ↓ | From scratch ↓ |
|:---|---:|---:|
| No layer swap | 41.1 | 41.0 |
| Layer swap in training, five seeds | 35.8 ± 1.2 | 35.8 ± 1.4 |
| Ensemble of three + pseudo-label rotation | 32.6 | **31.9** |
| Upper bound, with the day's labels | 30.6 | 29.5 |

One fine-tuning seed unless stated. The ensemble row is a second look at the test sentences. On the two held-out days of *imagined*
speech, every model stayed near chance.

## Installation

Python 3.11, PyTorch 2.11, CUDA 12.8. Install torch from the matching CUDA index first, then:

```bash
pip install -r requirements.txt
```

Training fits on one 24 GB GPU. Run all commands from the repository root.

## Data

The recordings are public on Dryad. Unpack each dataset into its folder:

| Dataset | Dryad | Folder |
|---|---|---|
| Kunz et al. 2025 | [doi:10.5061/dryad.gf1vhhn1j](https://doi.org/10.5061/dryad.gf1vhhn1j) | `data/kunz/`, with `isolatedVerbalBehaviors/`, `interleavedVerbalBehaviors/`, `train/` and `test/` |
| Willett et al. 2023 | [doi:10.5061/dryad.x69p8czpq](https://doi.org/10.5061/dryad.x69p8czpq) | `data/willett/`, with `train/` and `test/` (from the competition data) |
| Card et al. 2025 | [doi:10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85) | `data/card/`, one folder per session (from the processed neural data) |

Then build the cache and the splits:

```bash
python data/src/build_cache.py
python data/src/make_splits.py
python data/src/make_splits_kunz.py
```

This writes `cache/`, including `cache/splits.csv`. The Card T15 split for new days is already in `splits/`.

## Pre-training

Neither stage trains on validation or test sentences. Pre-training takes about 5 hours per run.

```bash
PRE="--region i6v --corpus P3 --cache-dir cache --splits-csv cache/splits.csv --max-bins 600 --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42"

# LeJEPA
python scripts/core/pretrain_jepa.py $PRE --preset none --pred-depths "" --select probe_nll --tag do0

# LeJEPA + CTC on attempted speech
python scripts/core/pretrain_jepa.py $PRE --preset none --pred-depths "" --ctc-weight 1 --ctc-behaviours AS --select probe_nll --tag tr_anchor

# CTC on attempted speech only
python scripts/core/pretrain_jepa.py $PRE --preset ctc_only --ctc-behaviours AS --select probe_phon_nll --tag ctconly
```

Each run writes `checkpoints/jepa_i6v_P3_strat_<tag>_<time>/`; stage 2 starts from its `last.pt`.

## Fine-tuning

```bash
FT="--region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol kunz --seed 42 --exclude-sessions kunz:t15.2025.01.05,kunz:t16.2024.12.18"
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 400 --patience 100"
S1=checkpoints/<stage-1 run>/last.pt

# from scratch
python scripts/core/finetune_ctc.py $FT $RCP --cell A --tag nd_scratch

# from a stage-1 run with a CTC head
python scripts/core/finetune_ctc.py $FT $RCP --cell C --pretrained $S1 --init-ctc-head --stage1-ctc-behaviours AS --tag nd_lejepa_ctc

# from plain LeJEPA
python scripts/core/finetune_ctc.py $FT $RCP --cell C --pretrained $S1 --stage1-ctc-behaviours AS --tag nd_lejepa

# recurrent baseline
python scripts/core/finetune_ctc.py $FT --cell A --arch gru --lr 0.02 --adam-eps 0.1 --weight-decay 1e-5 --dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --batch-size 64 --epochs 700 --patience 150 --tag nd_gru
```

`--exclude-sessions` keeps two recording days out of training, to be used as new days. The best checkpoint by validation
phoneme error rate is saved as `best_per.pt` in `checkpoints/ft_..._s<seed>_<time>/`. The paper uses seeds 42 and 1-4;
`scripts/offline/run_seeds.sh` trains seeds 1-4 of all five models.

## Evaluation

```bash
# validation, with a paired bootstrap against the reference
python scripts/core/eval_kunz_protocol.py --split val --run scratch=<run dirs> --run lejepa=<run dirs> --reference scratch

# is decoding of the held-out days above chance?
python scripts/new_days/newday_control.py --run lejepa=<run dir> --out logs/newday/control_val.json
```

Test scoring needs `--split test --final`, and refuses runs that were already scored. [`scripts/README.md`](scripts/README.md)
lists the scripts behind every experiment.

## Citation

```bibtex
@misc{steiner2026worldmodels,
  title  = {Are World Models the Answer to Non-Stationarity in Imagined-Speech Decoding?},
  author = {Alex Steiner},
  year   = {2026},
  url    = {https://github.com/alexsteinerr/wm-imagined-speech}
}
```

## Acknowledgements

The video (animation and soundtrack) and this README were made with
[Claude Code](https://claude.com/claude-code) (Anthropic), which was also used to clean up the code (comments, formatting
and small edits). The video uses [ManimGL](https://github.com/3b1b/manim).

## License

Copyright (c) 2026 Alex Steiner. The code is available under [CC BY-NC 4.0](LICENSE): free to use and adapt with credit,
but not commercially. The datasets keep their own licenses.
