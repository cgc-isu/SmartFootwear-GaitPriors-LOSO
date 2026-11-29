# SmartFootwear-GaitPriors-LOSO

**Reproducibility materials for:** *Population Gait Priors as Strong Baselines for Smart-Footwear-Based Sagittal Lower-Limb Kinematic Reconstruction during Naturalistic Urban Locomotion*

This repository is intended to document the footwear-only input pipeline, model training, 20-fold leave-one-subject-out (LOSO) partitions, population-template reconstruction, gait-phase sensitivity analysis, and participant-level statistical comparisons described in the manuscript.

## Scientific scope and interpretation

- **Participants:** 20 individuals, evaluated in 20 outer LOSO folds. Each final fold uses 17 training, 2 validation, and 1 held-out test participant.
- **Model inputs:** 38 bilateral footwear-derived channels (19 per foot): 16 plantar-pressure measurements, 10 pressure-derived features, and 12 footwear-mounted inertial measurements. Xsens-derived kinematics are supervision and evaluation references, **not inference features**.
- **Temporal observation:** the effective footwear encoder input is 1.0 s (60 samples) at 60 Hz. The configured 3.0-s dataset window is **not a reconstruction-model input** when video is disabled, but its indexing role must be retained to reproduce eligible samples. The final training stride is 30 frames (0.5 s); the reported final evaluation stride is 2 frames (~33.3 ms).
- **Prediction tasks:** current bilateral joint-angle estimates (six joints × three components), auxiliary future-angle targets at 150, 400, and 900 ms, and auxiliary locomotion/contact outputs. Reported sagittal error uses the `z` joint-angle component.
- **Template comparison:** mode-unconditioned, footwear-predicted-mode, and privileged annotated-mode oracle population templates; the completed-cycle mode vote and retrospectively determined gait-phase information mean the primary comparison is **not information-matched in a strictly causal sense**.
- **Estimated-phase sensitivity:** a separate comparison replaces reference gait phase with the DilatedTCN-TP phase-head estimate while preserving the completed-cycle mode vote.

Repository File Inventory

A detailed description of the repository structure and the functions of individual files is provided in SmartFootwear Repository File Inventory.

This document describes the purpose of the Python modules, including the ssvmocap package, model training and evaluation scripts, configuration files, LOSO participant assignments, and statistical analysis outputs.