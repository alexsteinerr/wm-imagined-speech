CONFIG = {
    # data
    "train_dir": "./data/",
    "subject_filter": "",  # only load files whose path contains this
    "exclude_files": ["_eval"],
    "seed": 42,
    "num_workers": 0,
    "stage2_behaviours": ["inner"],  # "attempted" or "inner" (imagined)
    "split_mode": "sentence_group",  # 70/15/15, grouped by sentence text
    "val_frac": 0.15,
    "test_frac": 0.15,
    "split_seed": 42,
    "norm_mode": "session",  # or "file": z-score each file on its own
    # samba
    "samba_d_model": 256,
    "samba_n_enc_layers": 2,
    "samba_n_dec_layers": 2,
    "samba_d_state": 16,
    "samba_n_heads": 4,
    "samba_window": 64,
    "samba_dropout": 0.0,
    "samba_causal_attn": False,
    "samba_use_mamba_ssm": False,
    "samba_mlp_ratio": 4,
    "samba_frame_len": 8,  # 8 bins = 160 ms
    "samba_frame_hop": 4,  # 80 ms
    "samba_scan_chunk": 8,
    # stage 2
    "fusion_type": "mlp",  # MLP over [z_v ; z_d]
    "aux_weight": 1.0,
    "blank_penalty": 0.01,
    "ctc_beam_width": 10,
    "batch_size": 16,
    "epochs": 150,
    "lr": 3e-4,
    "weight_decay": 1e-2,
    "grad_clip": 1.0,
    "warmup_ratio": 0.05,
    "eval_every": 1,
    "early_stop_patience": 30,
    "save_dir": "./checkpoints/",
    "detect_anomaly": False,
    "region_channels": {"i6v": list(range(0, 64)), "s6v": list(range(64, 128))},
    # stage 1
    "pretrain_lr": 3e-4,
    "pretrain_epochs": 200,
    "pretrain_batch_size": 32,
    "pretrain_weight_decay": 0.05,
    "pretrain_warmup_ratio": 0.05,
    "pretrain_early_stop_patience": 50,
    "pretrain_eval_every": 1,
    "amp": True,
    "pretrain_probe_every": 5,
    "jepa_lamb": 0.05,
    "jepa_recon_weight": 0.5,
    "jepa_mask_ratio": 0.5,
    "jepa_pred_depths": (2, 3),  # block outputs the predictor also targets
    "jepa_tau": 0.3,  # strata sampling, p ~ n^tau
    "jepa_m_min": 96,
    "jepa_num_slices": 256,
    "jepa_knots": 17,
    "jepa_d_proj": 128,
}
