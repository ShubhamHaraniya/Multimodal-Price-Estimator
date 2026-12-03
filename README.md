<div align="center">


<img src="assets/banner.svg" alt="Pixels + Prose = Price: multimodal product price prediction" width="100%"/>

<br/>

![SMAPE](https://img.shields.io/badge/SMAPE-40.795-ff9900?style=for-the-badge&labelColor=051f27)
![Params](https://img.shields.io/badge/Params-870M-1d7a8a?style=for-the-badge&labelColor=051f27)
![Latency](https://img.shields.io/badge/Inference-0.1s%20%2F%20sample-1d7a8a?style=for-the-badge&labelColor=051f27)
![CV](https://img.shields.io/badge/Validation-5--fold%20CV-1d7a8a?style=for-the-badge&labelColor=051f27)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/SigLIP-HuggingFace-FFD21E?logo=huggingface&logoColor=black)
![OpenCLIP](https://img.shields.io/badge/CoCa-OpenCLIP-1d7a8a)
![GLiNER](https://img.shields.io/badge/NER-GLiNER-8A63D2)

**A product's price is written in its photo *and* its catalog copy.**
**This repo reads both, and puts a number on it.**

[The Idea](#-the-idea) ·
[Architecture](#-architecture) ·
[Signal Hunting](#-signal-hunting) ·
[Scoreboard](#-scoreboard) ·
[Training Recipe](#-training-recipe) ·
[Efficiency](#-efficiency) ·
[What's Next](#-whats-next)

</div>

---

## 🎯 The Idea

> **Problem statement:** build a machine-learning model that predicts the *optimal price* of a product from its **textual details** and its **image**.

Text alone knows the *brand, pack size and quantity*. An image alone knows *how premium it looks* and *what category it sits in*. Neither one can tell if the two agree with each other, and that agreement is itself a pricing signal.

So the solution does three things:

| | Move | Why it works |
|---|---|---|
| **1** | Embed image + text **jointly** with two different vision-language models (SigLIP and CoCa) | Each model sees the product differently; their errors don't line up |
| **2** | Add **hand-built signals**: brand (via NER), pack size, keyword-correlation counts | Cheap, interpretable features the embeddings only partly capture |
| **3** | Train a **residual MLP per embedding**, then **blend** by optimizing SMAPE weights | Smooth regression head + ensemble diversity = lowest error in the table below |

---

## 🧬 Architecture

```mermaid
flowchart LR
    IN["🖼️ Image<br/>📝 Text"]:::input

    IN -->|"image + text"| SIG["SigLIP<br/><sub>base-patch16-256</sub>"]:::enc
    IN -->|"image + text"| COCA["CoCa<br/><sub>ViT-L-14</sub>"]:::enc
    IN --> FE["⚙️ Feature Engineering<br/><sub>brand · pack size · keyword counts</sub>"]:::fe

    SIG -->|"1536 × N"| MLP1["Residual MLP"]:::mlp
    COCA -->|"768 × N"| MLP2["Residual MLP"]:::mlp
    FE -->|"extracted features"| MLP1
    FE -->|"extracted features"| MLP2

    MLP1 -->|"price₁"| BLEND{{"Weighted Average<br/><sub>w₁ · w₂ via SMAPE-optimal search</sub>"}}:::blend
    MLP2 -->|"price₂"| BLEND
    BLEND --> OUT(["💲 Predicted Price"]):::out

    classDef input fill:#0a3944,stroke:#7fd6e4,color:#fff
    classDef enc fill:#12606d,stroke:#ff9900,color:#fff
    classDef fe fill:#3a2a0a,stroke:#ff9900,color:#fff
    classDef mlp fill:#1d7a8a,stroke:#fff,color:#fff
    classDef blend fill:#ff9900,stroke:#fff,color:#051f27
    classDef out fill:#051f27,stroke:#ff9900,color:#ff9900
```

Two parallel branches, one shared feature stream, one blended answer.

---

## 🔦 Signal Hunting

<details open>
<summary><b>1 · Cleaning the mess</b></summary>

<br/>

| What the data looked like | Fix |
|---|---|
| **Emojis in descriptions** | Regex removal, which cleaned **2,965 rows** |
| **Heavily skewed prices** (a spike near zero, long right tail) | `log(price + 1)` scaling, which gives a near-Gaussian target |
| **Outliers** (boxplot full of extreme points) | Derived `price_per_unit` from `price` and `pack_size`, then dropped outliers with the **1.5 × IQR** rule |

</details>

<details open>
<summary><b>2 · Mining the catalog text</b></summary>

<br/>

- **73 binary features**: each marks whether one specific word appears in the catalog text.
- **Correlation-derived features**: from those 73, two compact features were built by counting how many of the **top 5 positively** and **top 3 negatively** price-correlated words show up in a listing.
- **Numerical features**: `pack_size`, `num_bullet_points`, `text_length`, `quantity`.
- **Brand extraction**: the [GLiNER](https://github.com/urchade/GLiNER) NER model pulls brand names straight out of the text.
- **Feature impact check**: every derived feature was correlated against the scaled price to confirm it earns its place.

</details>

<details open>
<summary><b>3 · Embeddings, and why they help</b></summary>

<br/>

| Embedding | Dimension |
|---|---|
| **SigLIP** (`siglip-base-patch16-256`) | `1536 × N` |
| **CoCa** (`ViT-L-14`) | `768 × N` |

| Signal | What it captures |
|---|---|
| 📝 Text features | **Product semantics**: brand, size, quantity |
| 🖼️ Image embeddings | **Visual quality** and **category context** |
| 🔗 Cross-modal interaction | **Semantic consistency** between what the text says and what the image shows |

</details>

---

## 📊 Scoreboard

> **Metric: SMAPE. Lower is better.**
> Every row is a different *embedding → regressor* combination.

```text
 EMBEDDING · REGRESSOR                    ERROR (bar = SMAPE)                      SMAPE
 ──────────────────────────────────────────────────────────────────────────────────────
 Blend  CoCa + SigLIP · MLP  (final) 🏆   ████████████████████████████             40.795
 CoCa    · MLP                            ████████████████████████████             42.008
 SigLIP  · MLP                            █████████████████████████████            43.003
 SigLIP  · Category-Guided Predictor      ███████████████████████████████          45.820
 Blend   · Stacking                       █████████████████████████████████        48.800
 SigLIP  · Stacking                       ████████████████████████████████████     52.640
 CoCa    · Stacking                       ██████████████████████████████████████   55.920
 SigLIP  · LightGBM                       ██████████████████████████████████████   55.930
 CoCa    · XGBoost                        ████████████████████████████████████████ 59.030
```

**What the table says**

- **MLPs on embeddings beat tree models and stacking by a wide margin.** The best gradient-boosted result (SigLIP + LightGBM, 55.93) trails the final blend by roughly **15 SMAPE points**.
- **Stacking didn't pay off here.** It lost to a plain MLP on every embedding, including the combined one.
- **The blend adds a final polish.** Mixing CoCa and SigLIP predictions takes the best single model (42.008) down to **40.795**.

---

## 🛠️ Training Recipe

<details open>
<summary><b>The full setup</b></summary>

<br/>

| Knob | Setting |
|---|---|
| **Data split** | 5-fold cross-validation, `seed = 42` |
| **Target** | `log(price + 1)` |
| **Loss** | `0.7 × Huber(δ = 1.0) + 0.3 × L1` |
| **Model** | Residual MLP: `2048 → 1024 → 512` + 2 residual blocks, BatchNorm, GELU, Dropout ≈ 0.15 |
| **Optimizer** | AdamW (`lr = 1e-3`, `wd = 8.8e-X`) + `ReduceLROnPlateau` <!-- TODO: confirm the weight-decay exponent (it was unreadable on the slide) and replace X --> |
| **Regularization** | Gradient clip `2.0` · EMA `0.996` · AMP (mixed precision) |
| **Early stopping** | Patience = `7` |
| **Ensembling** | CoCa + SigLIP predictions blended with SMAPE-optimized weights |

</details>

```python
# the loss, in one line
loss = 0.7 * huber(pred, y, delta=1.0) + 0.3 * l1(pred, y)   # y = log1p(price)
```

**The stability stack:** Huber loss tempers outlier prices, while EMA, gradient clipping, mixed precision and early stopping keep training smooth across folds.

---

## ⚡ Efficiency

<table>
<tr>
<td width="50%" align="center">

### 🪶 Compact

**870M** parameters

Roughly **11%** of the **8B-parameter** budget.

</td>
<td width="50%" align="center">

### 🏎️ Fast

**0.1 s** per sample

Quick enough to price products at scale.

</td>
</tr>
</table>

---

## 🔭 What's Next

- [ ] **Unimodal cross-attention**: let text and image tokens attend to each other before pooling
- [ ] **Knowledge distillation**: compress the two-branch ensemble into a single student model
- [ ] **Fine-tune the embedding model** instead of keeping SigLIP and CoCa frozen
- [ ] **Generalize across a variegated products domain**: one model for very different categories


<div align="center">

**Built for the Amazon ML Challenge Finale**

Made by [Shubham Haraniya](https://github.com/ShubhamHaraniya) · if this helped you, drop a ⭐

<sub>Amazon is a trademark of Amazon.com, Inc. This project is an independent competition submission and is not affiliated with or endorsed by Amazon.</sub>

</div>
