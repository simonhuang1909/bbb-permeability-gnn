# Blood-Brain Barrier Permeability Prediction with a Hybrid GNN

This repository implements and evaluates a Graph Neural Network (GNN) to predict blood-brain barrier (BBB) permeability on the `BBB_Martins` benchmark from Therapeutics Data Commons (TDC). Rather than relying on a single random seed or a black-box architecture, the project tracks performance across a controlled ablation study (5 seeds under a scaffold split) and inspects what the model actually learns using atom-level occlusion, permutation importance, and partial dependence plots.

## Setup and Usage

The project runs on Python 3.10/3.11. Because `PyTDC` currently requires NumPy 1.x and bundles heavy single-cell genomics dependencies (`tiledbsoma`, `cellxgene-census`) that are unused for `BBB_Martins` and often fail to build on Windows, `requirements.txt` pins `numpy<2.0` alongside `PyTDC`'s lightweight runtime dependencies, and `PyTDC` is installed with `--no-deps`:

```bash
git clone https://github.com/simonhuang1909/bbb-permeability-gnn.git
cd bbb-permeability-gnn
pip install -r requirements.txt
pip install PyTDC --no-deps
```

To reproduce the baseline, train the hybrid GNN across 5 seeds, and generate the interpretability figures in `assets/`:

```bash
python src/baseline.py
python src/train.py
python src/explain.py
```

Running `src/train.py` saves the best validation checkpoint to `best_model.pt` and plots the training curves. `src/explain.py` loads that checkpoint to run the occlusion, permutation, and partial dependence analyses on the test set.

## Method and Architecture

All models are evaluated on the TDC `BBB_Martins` scaffold split ($\approx 2{,}000$ molecules), which groups structurally similar compounds into the same partition to test generalization to unseen chemical scaffolds.

As a reference baseline, `src/baseline.py` trains a 300-tree Random Forest on 2048-bit Morgan fingerprints. The neural approach starts from a 3-layer `GINEConv` network (`hidden_dim=64`, `dropout=0.2`) trained for 60 epochs with AdamW ($\text{lr}=10^{-3}$, weight decay $=10^{-4}$) and a `CosineAnnealingLR` schedule down to $\eta_{\min}=10^{-5}$.

A plain GNN using only `global_mean_pool` and raw atomic numbers has a clear blind spot for BBB permeability: averaging node embeddings washes out molecular size, and treating atomic numbers as continuous scalars imposes an artificial ordering on chemical elements. To address this, the final hybrid model (`src/model.py`, `src/dataset.py`) combines three changes. Atom features are one-hot encoded over common organic elements (`C, N, O, F, P, S, Cl, Br, I, other`) and hybridization states (`SP, SP2, SP3`), alongside degree, formal charge, hydrogen count, aromaticity, and ring membership (19 features per node, 3 per bond). Graph-level readout concatenates `global_mean_pool` and `global_add_pool` so both average composition and total size are preserved. Finally, eight global RDKit physicochemical descriptors (`MolWt`, `MolLogP`, `TPSA`, `NumHDonors`, `NumHAcceptors`, `NumRotatableBonds`, `RingCount`, `FractionCSP3`) are standardized strictly on the training split to avoid data leakage, passed through a 32-dimensional MLP with `LayerNorm`, and concatenated with the graph embedding before the classification head.

## Results

Every configuration was evaluated across the same 5 random seeds (`42` through `46`).

| Model | Valid ROC-AUC (5 seeds) | Test ROC-AUC (5 seeds) |
| :--- | :---: | :---: |
| Random Forest (Morgan Fingerprints) | $0.8393 \pm 0.0099$ | $0.8679 \pm 0.0035$ |
| GINE GNN (basic features) | $0.8363 \pm 0.0146$ | $0.8669 \pm 0.0113$ |
| GINE GNN (basic features + `CosineAnnealingLR`) | $0.8374 \pm 0.0106$ | $0.8687 \pm 0.0133$ |
| **Hybrid GINE GNN (One-Hot + mean/add + RDKit)** | **$0.8574 \pm 0.0102$** | **$0.8975 \pm 0.0072$** |

On a dataset of this size, a pure GNN barely separates itself from a Morgan-fingerprint Random Forest once multi-seed variance is accounted for. Adding `CosineAnnealingLR` mostly stabilizes validation convergence in the last 15 epochs without moving the mean much. The real jump comes from combining one-hot atom representations, sum/mean pooling, and global physicochemical descriptors: test ROC-AUC rises by nearly 3 points to $0.8975 \pm 0.0072$ (peaking at $0.9099$ on individual seeds) while cutting test variance almost in half.

![Training curves across 5 seeds](assets/training_curves.png)

## Interpretability and Error Analysis

To check whether the hybrid model relies on chemically meaningful patterns rather than dataset artifacts, `src/explain.py` inspects the two branches separately on the test set (`best_model.pt`, base test ROC-AUC $0.8916$).

### Physicochemical Branch: Permutation Importance and PDPs

Permuting each RDKit descriptor independently (20 repeats) shows that the model relies most heavily on `NumHDonors` ($+0.0413 \pm 0.0079$ ROC-AUC drop), `MolWt` ($+0.0238 \pm 0.0035$), and `MolLogP` ($+0.0089 \pm 0.0034$), followed by `FractionCSP3` ($+0.0065 \pm 0.0023$).

![Permutation feature importance for physicochemical descriptors](assets/physchem_importance.png)

At first glance, `TPSA` appears almost unused ($+0.0018 \pm 0.0023$), which would be surprising for brain permeability. Checking univariate ROC-AUC on the test set clarifies what happens: `TPSA` is actually the single strongest standalone predictor ($0.84$, negative direction), ahead of `NumHDonors` ($0.81$, $-$), `MolWt` ($0.78$, $-$), and `MolLogP` ($0.57$, $+$). Its low permutation importance and flat partial dependence curve are a classic collinearity effect: polar surface information is already captured by `NumHDonors` and the nitrogen/oxygen atoms seen by the GNN branch.

![Partial dependence plots for key physicochemical descriptors](assets/partial_dependence.png)

The partial dependence curves themselves match the physics of passive diffusion across a lipid bilayer. Predicted permeability $P(\text{BBB+})$ drops sharply as `NumHDonors` increases from $1$ to $4$ (reflecting the desolvation energy cost of breaking hydrogen bonds with water) and declines steadily above $300\text{--}400\text{ Da}$ as steric bulk hinders membrane diffusion. Increasing `MolLogP` raises predicted permeability up to $\log P \approx 3\text{--}4$ before saturating.

### Graph Branch: Atom-Level Occlusion

Masking each atom's feature vector one by one (while keeping graph connectivity and global descriptors fixed) measures the local sensitivity of the GNN branch via raw logit shifts $\Delta \text{logit}\_i = \text{logit}\_{\text{orig}} - \text{logit}\_{\text{masked}}$, avoiding `float32` sigmoid saturation on high-confidence predictions.

![Atom-level occlusion explanations on four test molecules](assets/molecule_explanations.png)

Inspecting high-confidence errors highlights the biological limits of 2D passive-diffusion modeling. The true negative and false negative on the right are two closely related penicillin derivatives (flucloxacillin and cloxacillin) differing by a single fluorine atom; on both, the GNN flags the polar $\beta$-lactam and amide core ($\text{TPSA} = 113$) as strongly BBB-negative ($0.003$ and $0.007$), pointing to an activity cliff near the dataset's binary $\log\text{BB}$ threshold. Conversely, the false positive (a phenothiazine derivative with $\text{MW} = 322$, $\text{TPSA} = 6$, $\log P = 4.63$) looks textbook-ideal for passive diffusion ($0.999$), which typically happens when a compound crosses passively but is actively cleared by efflux transporters such as P-glycoprotein (P-gp).

## Limitations

Predicting BBB permeability alone is only one constraint in central nervous system drug design. Optimizing blindly for this score would push molecules toward small, highly lipophilic, non-polar structures that fail in practice due to poor aqueous solubility, plasma protein binding, rapid CYP metabolism, off-target toxicity (e.g., hERG), or lack of hydrogen-bonding interactions needed for target affinity. Any downstream generative or screening use of this model would require coupling it with broader ADMET and drug-likeness objectives (such as QED, synthetic accessibility, and efflux prediction).
