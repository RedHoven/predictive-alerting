# Predictive Alerting

Incident detection pipeline for cloud workload telemetry using sliding-window feature engineering and deep learning.

## Problem Definition
Given a multivariate time-series dataset of cloud workload metrics, the task is to predict whether an incident (anomaly) will occur within a future horizon `H` timesteps, based on the preceding `W` timesteps of data. The dataset is imbalanced, with anomalies being relatively rare (6% in our case).

We frame the task as a binary classification problem: for each window of `W` timesteps, predict `1` if an anomaly occurs within the next `H` steps, and `0` otherwise. This allows us to evaluate models on their ability to provide early warnings of incidents, which is critical for proactive cloud operations. Alternatively, the problem could be framed as a regression task to predict the exact time until the next anomaly, but this would require more complex modelling and may be less robust given the noisy nature of real-world telemetry data.

Thus, the advantage of the binary classification framing is its simplicity, robustness, and practicality. Eg., when an anomaly is predicted, it can trigger an alert for human operators to investigate, without needing to specify the exact timing. The drawback is that, large enough horizon `H` may lead to more false positives, while too small `H` may miss early warnings. The choice of `H` is a key trade-off that can be tuned based on operational requirements.

Thus, the training data is constructed by sliding a window of size `W` across the time-series, extracting features from each window, and labelling it based on whether an anomaly occurs in the subsequent `H` steps: $\max(y_{w+1:w+H})$.

## Methods

To address the problem, we implement and compare two approaches:

### Windowed XGBoost

A gradient-boosted tree classifier trained on hand-crafted statistical features extracted from a sliding context window of `W` timesteps. Each window is summarised into a fixed-size feature vector capturing:

- **Current state** — the raw feature values at the last step in the window
- **Mean, STD** — per-feature mean and standard deviation over the window
- **Lower and Upper Ends** — 10th and 90th percentiles
- **Trend and its Volatility** — mean and standard deviation of first-order differences
- **Slope** — linear slope approximation `(last − first) / W`

The model predicts whether any anomaly occurs within the next `H` steps. Class imbalance is handled via `scale_pos_weight`.

XGBoost is chosen for its efficiency and strong performance on tabular data. Moreover, feature engineering compresses the $W \times F$ window into a compact set of informative features, reducing the input dimensionality and improving model interpretability. However, this approach relies heavily on the quality of the engineered features and may miss complex temporal patterns present in the raw data. Thus, the approach serves as a strong baseline for comparison against the more flexible, end-to-end Temporal CNN.

### Temporal CNN

An Inception-style residual convolutional neural network that operates directly on the raw $(W \times F)$ time-series window without manual feature engineering. The idea behind using the inception-based model is to capture multi-scale temporal patterns in each feature of the multi-variate time-series. I wanted to use 1D CNNs to capture local temporal dependencies. Feature order does not encode a meaningful spatial structure, so convolution across features (as in 2D CNNs) is not well-motivated. Thus, we could treat each feature as a separate channel. I looked at various architectures and found that the Inception-style model with residual connections is a good fit for this problem. The multi-scale convolutional filters can capture patterns at different temporal resolutions, while the residual connections help mitigate the vanishing gradient problem and allow for deeper networks. 

Other tricks like dilation could be used to increase the receptive field. This allow to get a larger context window without increasing the number of parameters. However, for a relatively short window size, the standard convolutional filters should be sufficient.

A CNN-based architecture was also chosen because for its efficiency. RNNs and Transformers could model longer-range dependencies, but given the relatively short window size and dataset scale, their additional capacity and training complexity are unlikely to provide a favorable bias-variance trade-off.

Thus, I don't claim that this is the optimal architecture for the problem, but it is a reasonable choice given the need to capture complex temporal patterns in the raw data.

The current Temporal CNN architecture consists of:

```mermaid
flowchart TD
    IN["Input\n(batch × W × F)"]
    PERM["Permute -> (batch × F × W)"]

    IN --> PERM

    subgraph B1["InceptionResidualBlock 1  (in=F -> out=144)"]
        direction TB
        SPLIT1((" "))
        BN1["Bottleneck Conv1d 1×1\n(F -> 16)"]
        P1A["Conv1d 1×1\n(16 -> 32)"] & P1B["Conv1d 3×1\n(16 -> 32)"] & P1C["Conv1d 5×1\n(16 -> 32)"] & P1D["Conv1d 7×1\n(16 ->32)"]
        P1E["MaxPool1d 3×1\n+ Conv1d 1×1\n(F -> 16)"]
        CAT1["Concat -> 128 + 16 = 144 ch"]
        BNorm1["BatchNorm1d + Dropout1d"]
        SKIP1["Conv1d 1×1\n(F -> 144)"]
        ADD1(["Add + ReLU"])

        SPLIT1 --> BN1
        SPLIT1 --> P1E
        SPLIT1 --> SKIP1
        BN1 --> P1A & P1B & P1C & P1D
        P1A & P1B & P1C & P1D & P1E --> CAT1 --> BNorm1
        BNorm1 --> ADD1
        SKIP1 --> ADD1
    end

    subgraph B2["InceptionResidualBlock 2  (in=144 -> out=144)"]
        direction TB
        SPLIT2((" "))
        BN2["Bottleneck Conv1d 1×1\n(144 -> 16)"]
        P2A["Conv1d 1×1\n(16 -> 32)"] & P2B["Conv1d 3×1\n(16 -> 32)"] & P2C["Conv1d 5×1\n(16 -> 32)"] & P2D["Conv1d 7×1\n(16 -> 32)"]
        P2E["MaxPool1d 3×1\n+ Conv1d 1×1\n(144 -> 16)"]
        CAT2["Concat -> 144 ch"]
        BNorm2["BatchNorm1d + Dropout1d"]
        ADD2(["Add + ReLU"])

        SPLIT2 --> BN2
        SPLIT2 --> P2E
        SPLIT2 --> ADD2
        BN2 --> P2A & P2B & P2C & P2D
        P2A & P2B & P2C & P2D & P2E --> CAT2 --> BNorm2
        BNorm2 --> ADD2
    end

    PERM --> SPLIT1
    ADD1 --> SPLIT2

    PROJ["Projection Conv1d 1×1\n(144 -> 32) + ReLU"]
    GAP["AdaptiveAvgPool1d\n(32 × W -> 32 × 1)"]
    FLAT["Flatten -> (batch x 32)"]
    DROP["Dropout 0.3"]
    LINEAR["Linear (32 -> 1)"]
    OUT["Output logit\n-> sigmoid -> anomaly probability"]

    ADD2 --> PROJ --> GAP --> FLAT --> DROP --> LINEAR --> OUT
```

The model is trained with `BCEWithLogitsLoss` with `pos_weight` for class imbalance, Adam optimiser, and cosine annealing LR schedule.

## Threshold and Parameter Tuning

The model outputs the probability that an incident will occur within the next H timesteps. To convert this into a binary prediction, a decision threshold is applied.

For the current implementation, a fixed threshold of 0.5 is used. In practice, the threshold is a hyperparameter (THRESHOLD in the code) that can be tuned on a validation set, along with other hyperparameters such as learning rate, window size W, or horizon H. Tuning allows the model to balance precision and recall according to operational requirements, particularly in imbalanced settings where incidents are rare.

Adjusting the threshold in code simply means changing the THRESHOLD hyperparameter used when binarizing the predicted probabilities.


## Results

You can find the final evaluation results below. The windowed XGBoost slightly outperforms the Temporal CNN both on the training and test sets, achieving around 0.78 F1 on train and 0.48 F1 on test, compared to 0.40 F1 on train and 0.37 F1 on test for the Temporal CNN. As the CNN model was trained for only 5 epochs, it is possible that with more training it could achieve better performance. However, the current results suggest that the windowed XGBoost is a strong baseline for this problem, and that the Temporal CNN may require further tuning or architectural adjustments to outperform it.

```
======================================================================
FINAL SUMMARY REPORT
======================================================================

  Dataset          : cloud-anomaly-dataset.csv
  Total samples    : 277,570
  Anomalies (1)    : 16,654  (6.00%)
  Normal    (0)    : 260,916  (94.00%)

  Hyperparameters
    W (window)     : 100
    H (horizon)    : 10
    test_ratio     : 0.2

──────────────────────────────────────────────────────────────────────
  Model                 Split       Acc     Prec      Rec       F1
──────────────────────────────────────────────────────────────────────
  XGBoost (windowed)    train    0.7886   0.7546   0.8040   0.7785
  XGBoost (windowed)    test     0.5132   0.4730   0.4853   0.4791
  Temporal CNN          train    0.5219   0.4764   0.3474   0.4018
  Temporal CNN          test     0.5061   0.4501   0.3187   0.3732
======================================================================
```


## Prerequisites

**Python 3.10+** is required.

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Key packages: `torch`, `xgboost`, `scikit-learn`, `pandas`, `numpy`.



## Dataset and Artifacts

Download `cloud-anomaly-dataset.csv` and `artifacts/` from:

> [Google Drive](https://drive.google.com/drive/folders/1qjOsbxhYEq7k0D-ft8Xnqi4fpOHkYMmU?usp=sharing)

Place the file in the project root directory alongside `predictive_alerting.py`.

## Usage

### Train all models

```bash
python predictive_alerting.py -W 100 -H 10
```

Trained models and metadata are saved to `artifacts/`. Running again will overwrite models of the same type while preserving others.

### Skip training and run evaluation only

```bash
python predictive_alerting.py --no-train
```

Loads models from `artifacts/` and runs evaluation only. Window/horizon parameters are read from the saved metadata automatically.

###  Argument reference

| Argument | Default | Description |
|---|---|---|
| `--dataset PATH` | `cloud-anomaly-dataset.csv` | Path to the CSV dataset |
| `-W INT` | `50` | Context window size (timesteps) |
| `-H INT` | `3` | Forecast horizon (timesteps ahead) |
| `--test_ratio FLOAT` | `0.2` | Fraction of data held out for testing |
| `--no-train` | — | Skip training; load models from `artifacts/` |

### Enabling/disabling models

Edit `MODELS_TO_TRAIN` at the top of `predictive_alerting.py`:

```python
MODELS_TO_TRAIN = ["xgboost_windowed", "temporal_cnn"]  # train both
MODELS_TO_TRAIN = ["xgboost_windowed"]                  # windowed XGBoost only
MODELS_TO_TRAIN = []                                    # nothing (use --no-train)
```



## Project Structure

```
predictive-alerting/
├── predictive_alerting.py   # main pipeline
├── requirements.txt
├── cloud-anomaly-dataset.csv
└── artifacts/               # saved models (created on first train run)
    ├── xgboost_windowed.json
    ├── temporal_cnn.pt
    └── metadata.json
```
