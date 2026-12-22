# LogFiT-Based Log Anomaly Detection

**Research prototype for self-supervised log anomaly detection using a pretrained language model and Masked Sentence Prediction (MSP).**

> **Research status:** This repository contains HDFS data-preparation code, MSP input preparation, a small MSP training pilot, and preliminary scoring scripts. It is an active research prototype, not a finished or fully validated anomaly-detection system. The planned RAG and cross-source correlation extensions are described below but are **not implemented yet**.

## 1. Project overview

System and application logs record events such as service starts, authentication activity, file-system operations, failures, and network or application errors. Their sequences can contain signals of abnormal system behaviour, but manually labelled anomalies are often limited.

This research investigates a self-supervised approach based on **LogFiT (Log Anomaly Detection Using Fine-Tuned Language Models)**. The central idea is to adapt a pretrained language model to the patterns of normal logs, then use its ability to predict masked tokens as a signal of how well an unseen log sequence matches those learned patterns.

The current implementation uses the **HDFS_v1 dataset from LogHub**. It maps the dataset's event IDs to their corresponding log-template text, creates fixed-size event chunks, trains a small RoBERTa-based MSP pilot using normal training data, and calculates masked-token top-k scores for validation examples.

### Research direction

The broader dissertation research direction is to investigate three related capabilities:

1. **LogFiT-style baseline:** learn normal log patterns with self-supervised MSP and assess whether masked-token prediction scores can distinguish normal from anomalous HDFS blocks.
2. **RAG-based contextual support (planned):** retrieve relevant historical incidents, log examples, or technical context to help explain an alert. Retrieval is intended to support investigation and explanation; it should not be described as an anomaly detector unless experiments demonstrate that role.
3. **Cross-source log correlation (planned):** investigate whether related events from different sources, such as HDFS and Windows Event Logs, can be correlated using time, identity, event sequence, and semantic context.

Only the HDFS preparation and early MSP pilot components are currently present in this repository. The RAG and cross-source components remain future work.

## 2. Research objectives

- Prepare a reproducible HDFS_v1 dataset split at the **block level**.
- Keep anomalous blocks out of the self-supervised training split.
- Convert ordered HDFS event-ID sequences into text using the published HDFS event templates.
- Divide long sequences into 16-event chunks while retaining block IDs and labels for later block-level aggregation.
- Implement and inspect an event-aware MSP training and scoring pipeline using RoBERTa.
- Assess anomaly scores at block level rather than treating correlated chunks from the same block as independent samples.
- In later work, compare the baseline with contextual retrieval and cross-source correlation extensions using a fixed evaluation protocol.

## 3. Background: LogFiT and MSP

The published LogFiT approach fine-tunes a pretrained BERT-family language model on normal log data using a self-supervised masked prediction objective. During evaluation, it uses top-k masked-token prediction accuracy as an anomaly score: a sequence that is harder for the model to predict is a potential deviation from the normal patterns learned during training.

In the LogFiT paper, the MSP procedure selects a proportion of log sentences and masks tokens within selected sentences. The paper describes default settings of approximately 50% of sentences selected and 80% of tokens within selected sentences masked. The model's top-k prediction accuracy is then used with a threshold to distinguish normal from anomalous log data.

**Important implementation distinction:** this repository currently uses LogHub's preprocessed HDFS event traces and event-template text. It chunks the ordered event sequence into 16-event units and treats each event template as a sentence-like unit for masking. This is an adaptation for the available HDFS representation; it should not be presented as an exact reproduction of every detail of the original LogFiT implementation. The current masking, training, and thresholding code still requires a method-level audit against the paper before making a claim of faithful reproduction.

## 4. Dataset

### HDFS_v1

The current dataset is **HDFS_v1**, distributed through the LogHub project. HDFS_v1 contains log traces grouped by HDFS block ID and a ground-truth normal/anomaly label for each block. The LogHub description explains that each trace is associated with a block ID and labelled as normal or anomalous.

Dataset source: [LogHub – HDFS](https://github.com/logpai/loghub/tree/master/HDFS)

The local preparation code uses these files from the HDFS_v1 preprocessed directory:

```text
data/raw/HDFS_v1/preprocessed/
├── anomaly_label.csv
├── Event_traces.csv
└── HDFS.log_templates.csv
```

The raw `HDFS.log` file is also part of the downloaded dataset, but the current `prepare_hdfs_data.py` workflow uses the preprocessed event traces, labels, and template mapping.

### Dataset counts observed during preparation

| Item | Count |
|---|---:|
| Total HDFS blocks | 575,061 |
| Normal blocks | 558,223 |
| Anomalous blocks | 16,838 |
| Event templates | 29 |

These are counts observed in the downloaded HDFS_v1 files used in this project.

### Preprocessing and split strategy

The current preparation script:

1. Loads event traces, ground-truth block labels, and event templates.
2. Maps each event ID to its template text.
3. Joins event traces and labels by block ID.
4. Splits **normal blocks** into 80% training, 10% validation, and 10% test partitions.
5. Splits **anomalous blocks** between validation and test (50% each); anomalous blocks are not included in training.
6. Uses random seed `42` for the split.
7. Chunks each ordered event sequence into units of 16 events and saves the block ID, label, split, chunk index, event IDs, and text in JSONL files.

The split is performed by block ID, before chunking. The verification script reported zero block overlap between train, validation, and test.

| Split | Unique normal blocks | Unique anomalous blocks | Total unique blocks | Chunks |
|---|---:|---:|---:|---:|
| Train | 446,578 | 0 | 446,578 | 815,447 |
| Validation | 55,822 | 8,419 | 64,241 | 116,343 |
| Test | 55,823 | 8,419 | 64,242 | 116,372 |

**Interpretation note:** validation and test are stratified by the split procedure above; their anomaly prevalence is not the same as the natural HDFS_v1 prevalence. Any reported precision, accuracy, or alert rate should therefore state the evaluation sample and prevalence. Do not assume these values directly represent production prevalence.

### Sequence length check

For the training chunks, the token-length inspection reported:

- Minimum: 16 tokens
- Maximum: 356 tokens
- Average: 199.01 tokens
- Chunks above 512 tokens: 0

This check was performed on the training chunks. Re-run the validation and test checks if the preprocessing method or dataset changes.

## 5. Current pipeline

```text
HDFS_v1 preprocessed files
        |
        v
Join block labels + event traces + event templates
        |
        v
Block-level split (normal-only training)
        |
        v
Map event IDs to template text
        |
        v
Chunk ordered traces into 16-event paragraphs
        |
        +------------------------------+
        |                              |
        v                              v
Normal training chunks           Validation / test chunks
        |                              |
        v                              v
Event-aware MSP masking          Masked-token prediction scoring
        |                              |
        v                              v
RoBERTa MSP pilot                Top-k token accuracy per chunk
                                       |
                                       v
                              Aggregate chunk scores by block
                                       |
                                       v
                         Threshold calibration and final evaluation
                              (not yet completed)
```

The score direction currently used is: **higher top-k masked-token accuracy indicates a better match to learned normal patterns; lower scores may indicate a deviation.** A low score is not proof of an attack or root cause. Threshold selection and evaluation must be performed using held-out validation and test data with care.

## 6. Repository structure

```text
Anomaly-Detection/
├── README.md
├── .gitignore
├── requirements.txt
├── detect.py
└── src/
    ├── analyze_msp_scores.py
    ├── check_all_token_lengths.py
    ├── check_token_length.py
    ├── prepare_data.py
    ├── prepare_hdfs_data.py
    ├── score_msp.py
    ├── score_msp_full_validation.py
    ├── train.py
    ├── train_msp.py
    ├── train_msp_pilot.py
    └── verify_hdfs_data.py
```

### Script descriptions

| File | Purpose | Current status / notes |
|---|---|---|
| `src/prepare_data.py` | Creates small paragraph examples from the local demonstration log file. | Small preprocessing demonstration; not the HDFS experiment. |
| `src/prepare_hdfs_data.py` | Maps HDFS event IDs to templates, creates block-level splits, chunks traces, and writes JSONL files. | Implemented and run on HDFS_v1. |
| `src/verify_hdfs_data.py` | Checks split counts, labels, and block overlap. | Run; reported no block overlap. |
| `src/check_token_length.py` | Checks token length for an example paragraph. | Diagnostic utility. |
| `src/check_all_token_lengths.py` | Checks token lengths across the training chunks. | Run on the training split; no training chunk exceeded 512 tokens. |
| `src/train.py` | Small masked-language-model training experiment using the local demonstration logs. | Toy/prototype experiment using only eight synthetic log lines; not the HDFS MSP experiment and not evidence of LogFiT performance. |
| `src/train_msp.py` | Prepares and checks event-aware MSP inputs. | Used to inspect masking, event boundaries, and labels. |
| `src/train_msp_pilot.py` | Runs a small RoBERTa MSP training pilot. | Run on 100 normal HDFS paragraphs for one epoch; not full-scale training. |
| `src/score_msp.py` | Scores a small validation sample using top-k masked-token accuracy. | Run on 100 validation paragraphs. |
| `src/analyze_msp_scores.py` | Aggregates pilot chunk scores by block and summarizes labels. | Run on the small pilot score file. |
| `src/score_msp_full_validation.py` | Selects a larger balanced sample of normal and anomalous validation blocks and scores their chunks. | Script has been created; completion and results have not yet been confirmed. It may be slow on CPU. |
| `detect.py` | Intended entry point for a future detection workflow. | Currently a placeholder; no complete end-to-end detection command is implemented. |

## 7. Preliminary implementation results

The following are **pilot observations**, not final research results or benchmark claims.

### MSP pilot training

- Training sample: 100 normal training paragraphs.
- Epochs: 1.
- Device: CPU.
- Average training loss reported by the pilot: `0.7496`.

Training loss shows that the pilot optimization ran; by itself it does not demonstrate anomaly-detection quality.

### Small validation scoring pilot

- Validation sample: 100 paragraphs.
- Average top-5 masked-token prediction accuracy: `0.9656`.
- The block-level analysis contained 30 normal blocks and 4 anomalous blocks:

| Label | Blocks in pilot sample | Mean top-5 score |
|---|---:|---:|
| Normal | 30 | 0.9732 |
| Anomaly | 4 | 0.8971 |

The small sample showed a difference in mean scores, but only four anomalous blocks were represented. This sample is too small to establish reliable separation, choose a final threshold, or support claims about precision, recall, F1, ROC-AUC, or generalization.

### What has not yet been established

- A fully audited, paper-faithful LogFiT implementation.
- Full-scale MSP training on all 815,447 training chunks.
- A validated anomaly threshold chosen on the full validation protocol.
- Final block-level test metrics (precision, recall, F1, specificity, ROC-AUC, or PR-AUC).
- Statistical significance, repeated-seed stability, or comparison against baseline detectors.
- RAG-based incident retrieval or Windows Event Log integration.
- Cross-source correlation between HDFS and Windows events.

No final anomaly-detection performance claim should be made until these experiments are completed and reported.

## 8. Requirements and local environment

The current `requirements.txt` lists:

```text
torch
transformers
datasets
accelerate
numpy
pandas
scikit-learn
tqdm
```

The dependency versions are currently **not pinned**, so a fresh installation may resolve to different versions. A tested, version-locked environment file has not yet been added.

The early pilot was run locally on Windows with Python 3.13.14 and a CPU-only PyTorch installation (`torch.cuda.is_available()` returned `False`). The pilot therefore ran on CPU. Hardware acceleration and a reproducible CUDA setup have not yet been established for this repository.

### Create an environment (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks script activation under your organisation's policy, follow the approved environment procedure for your machine; do not disable security controls to run this project.

## 9. Dataset setup

The dataset is not stored in this Git repository. The `.gitignore` excludes `data/raw/` and `data/processed/` so that large dataset files and generated outputs are not accidentally committed to this public repository.

1. Obtain the **HDFS_v1** dataset from [LogHub's HDFS page](https://github.com/logpai/loghub/tree/master/HDFS).
2. Place the extracted HDFS_v1 dataset under:

   ```text
   data/raw/HDFS_v1/
   ```

3. Confirm that these files exist:

   ```text
   data/raw/HDFS_v1/preprocessed/anomaly_label.csv
   data/raw/HDFS_v1/preprocessed/Event_traces.csv
   data/raw/HDFS_v1/preprocessed/HDFS.log_templates.csv
   ```

4. Keep the dataset version and source citation in any dissertation or experiment report.

## 10. Running the current scripts

Run commands from the repository root after installing dependencies and placing HDFS_v1 in the expected directory.

### Prepare and verify HDFS data

```powershell
python .\src\prepare_hdfs_data.py
python .\src\verify_hdfs_data.py
```

Expected output files:

```text
data/processed/hdfs/train.jsonl
data/processed/hdfs/validation.jsonl
data/processed/hdfs/test.jsonl
```

### Check token lengths

```powershell
python .\src\check_all_token_lengths.py
```

### Run the MSP pilot

The pilot currently expects a local pretrained RoBERTa checkpoint at `models/logfit_roberta`. Model folders are excluded from Git and are not included in this repository. The process for provisioning this base checkpoint has not yet been consolidated into a single documented setup script; the pilot is therefore not a one-command, clean-clone reproduction at this stage.

Once the required checkpoint is present:

```powershell
python .\src\train_msp_pilot.py
```

### Score and analyze the small validation pilot

After the pilot model has been saved:

```powershell
python .\src\score_msp.py
python .\src\analyze_msp_scores.py
```

### Larger validation sample script

The following script was prepared to score a larger balanced sample of validation blocks. It has not yet been confirmed as completed and may take substantial time on CPU:

```powershell
python .\src\score_msp_full_validation.py
```

Do not use the test split to tune the threshold. Fix the model and threshold using the training and validation protocol first, then use the test split for final evaluation.

## 11. Evaluation protocol to complete

For a defensible research evaluation, the next stages should include:

1. Audit the MSP implementation against the original LogFiT paper and document every adaptation.
2. Establish a reproducible baseline model and training configuration.
3. Train using normal training blocks only.
4. Generate scores for all relevant validation blocks and aggregate chunk scores to the block level.
5. Choose the anomaly threshold using validation data only; record the threshold-selection method and sensitivity to alternative thresholds.
6. Freeze the model and threshold before evaluating the test split.
7. Report block-level precision, recall, F1-score, specificity, ROC-AUC, and PR-AUC where appropriate, with the confusion matrix and sample prevalence.
8. Compare against simple baselines and repeat experiments with fixed or multiple random seeds as resources allow.
9. Report runtime, memory use, hardware, software versions, and any exclusions.

Because each HDFS block may generate multiple chunks, chunk-level metrics alone can overstate the effective sample size. The block should be the primary evaluation unit when the ground-truth label is assigned per block.

## 12. Planned dissertation extensions

These are research plans, not current repository features.

### 12.1 Retrieval-Augmented Generation (RAG) for investigation context

A future RAG component may retrieve similar historical log sequences, incident records, runbooks, or relevant documentation after an anomaly candidate is produced. A language model could then summarize the retrieved evidence and provide traceable references for an analyst.

The evaluation should distinguish:

- **Detection:** whether the log sequence is anomalous.
- **Retrieval:** whether the system retrieves relevant historical context.
- **Explanation:** whether the generated explanation is supported by the retrieved evidence.

RAG should not be credited with improving detection unless a controlled experiment shows measurable detection improvement.

### 12.2 Cross-source log correlation

A planned extension may correlate events from HDFS and Windows Event Logs. Candidate correlation signals include timestamps, user or service identities, host identifiers, event order, and semantic similarity. The work will need a clearly defined time-alignment strategy, source-specific normalization, and a protocol for handling missing or inconsistent identifiers.

This integration is not present in the current code. No cross-source detection results are available yet.

### 12.3 Comparative experiments

Once implemented, a possible comparison is:

- LogFiT-style MSP baseline.
- Baseline plus retrieval context.
- Baseline plus cross-source correlation.
- Combined system.

The exact experimental design, data sources, labels, and metrics must be finalized before results are reported.

## 13. Known limitations

- The current MSP training run is a small feasibility pilot, not full-scale training.
- The current HDFS implementation uses preprocessed event IDs and templates and a 16-event chunking adaptation.
- The original LogFiT method has not yet been fully audited or reproduced line by line.
- The small validation pilot includes only four anomalous blocks.
- The larger validation scoring script's execution is not yet confirmed.
- Threshold calibration and final test evaluation are not complete.
- `detect.py` is currently empty/a placeholder.
- RAG, Windows Event Log ingestion, and cross-source correlation are planned but not implemented.
- Model checkpoints and datasets are excluded from GitHub; reproducing experiments requires obtaining the data and provisioning the model checkpoint locally.
- `requirements.txt` is not version-pinned, and the reported local environment is CPU-only.

## 14. Reproducibility and responsible reporting

- Keep the original dataset unchanged and record its source and version.
- Record the random seed, split method, model checkpoint, masking settings, top-k value, threshold method, and software versions for each experiment.
- Keep train, validation, and test blocks disjoint.
- Do not train on anomalous labels when claiming normal-only self-supervised training.
- Do not tune the threshold on the test set.
- Report both the number of blocks and number of chunks; these are not interchangeable.
- Treat a low model score as an anomaly candidate, not proof of malicious activity.
- Do not upload private logs, credentials, customer data, model secrets, or restricted datasets to this public repository.

## 15. References

1. C. Almodovar, F. Sabrina, S. Karimi, and S. Azad, “LogFiT: Log Anomaly Detection Using Fine-Tuned Language Models,” *IEEE Transactions on Network and Service Management*, vol. 21, no. 2, pp. 1715–1723, April 2024. DOI: [10.1109/TNSM.2024.3358730](https://doi.org/10.1109/TNSM.2024.3358730). [IEEE Xplore](https://ieeexplore.ieee.org/document/10414427/)
2. W. Xu, L. Huang, A. Fox, D. Patterson, and M. Jordan, “Detecting Large-Scale System Problems by Mining Console Logs,” in *Proceedings of the 22nd ACM Symposium on Operating Systems Principles (SOSP)*, 2009. [Paper and dataset information](https://nas.iiis.tsinghua.edu.cn/~weixu/sospdata.html).
3. J. Zhu, S. He, P. He, J. Liu, and M. R. Lyu, “Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics,” in *IEEE International Symposium on Software Reliability Engineering (ISSRE)*, 2023. [LogHub repository](https://github.com/logpai/loghub).

## 16. Research disclaimer

This repository is a work in progress supporting an academic research project. The preliminary outputs are implementation checks and pilot observations only. They must not be represented as final validated results, production-ready security detection, or proof that a given event is malicious. Final conclusions should be based on a complete, documented evaluation and the dissertation's approved methodology.

---

**Repository:** [https://github.com/Reshmi423/Anomaly-Detection](https://github.com/Reshmi423/Anomaly-Detection)  
**Last README review:** 22 December 2026
