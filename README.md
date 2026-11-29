# BirdCLEF+ 2026 — Acoustic Species Classification

A Kaggle competition project focused on multi-label acoustic species identification using deep learning, pretrained audio representations, temporal sequence modeling, and ensemble learning.

## 1. Project Overview

[BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) is an ecological audio classification competition focused on identifying animal species from passive acoustic recordings collected in the Pantanal wetlands of Brazil.

The task involves predicting the presence of 234 target classes from audio recordings, including birds and other wildlife.

This project develops a Kaggle-oriented inference pipeline that integrates pretrained audio models, temporal modeling, complementary sound event detection, and ensemble-based post-processing.

**Main notebook:** `birdclef_2026_solution.ipynb`

## 2. Methodology

The pipeline processes 60-second soundscape recordings as twelve consecutive 5-second windows at 32 kHz.

### 2.1 Audio Feature Extraction

- **Google Perch v2:** Uses a pretrained bioacoustic model to extract 1,536-dimensional audio embeddings and classification logits.
- **ONNX Runtime:** Provides an efficient CPU inference backend, with TensorFlow SavedModel as an alternative.
- **Feature Caching:** Reuses precomputed Perch features when available to reduce redundant computation.

### 2.2 Temporal Modeling

The pipeline incorporates sequence-based models to capture temporal dependencies across consecutive audio windows.

- **ProtoSSM:** Learns temporal patterns and class-specific representations using prototype-based classification.
- **ResidualSSM:** Learns residual corrections to refine initial predictions.
- **Contextual Information:** Incorporates recording-site and time-related information to improve prediction consistency.

### 2.3 Complementary SED Modeling

A public distilled Sound Event Detection (SED) ensemble provides an additional source of acoustic evidence.

The model processes log-Mel spectrograms and generates window-level predictions. Its outputs complement the Perch-based sequence predictions.

### 2.4 Ensemble Learning

The final pipeline combines three branches with different contributions:

| Branch | Weight | Role |
|---|---:|---|
| Model_22 | 1% | Perch-based sequence modeling and prediction diversity |
| Model_51 | 4% | PSSM-based auxiliary predictions |
| Model_74 | 95% | Main sequence and SED ensemble |

Within Model_74, Perch/ProtoSSM and SED predictions are combined using a 60:40 rank-based weighting strategy.

An optional BirdNET branch provides additional predictions for mapped bird classes when the required model and labels are available.

### 2.5 Post-processing

Several post-processing strategies are applied to improve prediction consistency:

- Confidence-based SED spike rescue.
- Temporal consistency adjustments.
- Taxonomy-aware smoothing across related genera and taxonomic classes.
- Sonotype mirroring for selected related labels.
- Prediction validation and row-alignment checks before submission.

The current version includes a targeted SED rescue adjustment in Model_74:

- `RANK_LOW_THR = 0.85`
- `SED_ONLY_BLEND = 0.18`

## 3. Implementation Highlights

My work focuses on integrating publicly available competition resources into a unified inference workflow, configuring the ensemble, and refining the final prediction pipeline.

Key implementation aspects include:

- Organizing multiple public model branches under a unified configuration.
- Integrating Perch embeddings, sequence modeling, and complementary SED predictions.
- Configuring branch-level and intra-model ensemble weights.
- Adjusting the SED rescue mechanism to incorporate additional confident detections.
- Implementing robust output checks for prediction alignment, probability validity, and submission formatting.
- Documenting model dependencies and inference procedures for reproducibility.

The project builds upon publicly shared models and competition solutions. The original architectures, pretrained weights, and upstream implementations are credited to their respective authors.

## 4. Technologies

- **Programming:** Python
- **Deep Learning:** PyTorch, TensorFlow
- **Audio Processing:** librosa, soundfile
- **Model Inference:** ONNX Runtime, TensorFlow Lite
- **Data Processing:** NumPy, Pandas, scikit-learn
- **Environment:** Kaggle Notebooks

## 5. Running the Notebook

This project is designed to run in the Kaggle environment rather than as a standalone local application.

The competition audio data and pretrained model assets are relatively large, so they are attached directly as Kaggle inputs instead of being uploaded to GitHub.

### Required Kaggle Inputs

Before execution, attach the following resources:

1. **Competition Data:** BirdCLEF+ 2026.
2. **Pretrained Model:** Google Bird Vocalization Classifier (Perch v2 CPU).
3. **ONNX Model:** `perch-onnx-for-birdclef-2026` by Rishikesh Jani.
4. **SED Models:** `BC2026-Distilled-SED-Public` by Tucker Arrants.
5. **Sequence Model Checkpoints:** `sgkfk-202604041716` by hideyukizushi, used by the Model_22 branch.
6. **Environment Dependencies:** `tf-wheels` by ashok205 for offline TensorFlow installation when required.

### Optional Resources

- `perch-meta` for reusing precomputed Perch features. The notebook can rebuild the cache if it is unavailable.
- `birdnet-v2-4-tflite` for the optional BirdNET prediction branch.
- `perch_v2_no_dft.onnx` as an alternative Perch inference model.

### Execution

1. Import `birdclef_2026_solution.ipynb` into Kaggle Notebooks.
2. Attach the competition data and required public resources.
3. Use the CPU environment and disable Internet access.
4. Run the notebook sequentially.
5. The final inference pipeline generates `submission.csv`.

The notebook also includes a dry-run fallback for checking submission formatting when the hidden test data is unavailable. Such a dry run should not be interpreted as an actual competition evaluation.

## 6. Acknowledgements

This project builds upon publicly available resources and research contributions from the Kaggle community.

- [BirdCLEF+ 2026 Competition](https://www.kaggle.com/competitions/birdclef-2026)
- [Google Perch v2](https://www.kaggle.com/models/google/bird-vocalization-classifier)
- [Tucker Arrants — Distilled SED](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed)
- [Tucker Arrants — Distilled SED Dataset](https://www.kaggle.com/datasets/tuckerarrants/bc2026-distilled-sed-public)
- [yukiZ — Perch + ProtoSSM + ResidualSSM](https://www.kaggle.com/code/hideyukizushi/bird26-reproduce-perch-protossm-resssm-inf-train)
- [Rishikesh Jani — Perch ONNX](https://www.kaggle.com/datasets/rishikeshjani/perch-onnx-for-birdclef-2026)

Additional branch implementations and experimental references are identified in the notebook comments, including the exp019/EoS4 and PowerOptimization branches.

All upstream authors retain credit for their original implementations and model assets. Please respect the respective licenses and usage conditions when reusing these resources.
