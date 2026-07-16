# Low-rank classification of butterflies from raw spatio-spectral images

**Author**  
Moussinou MAMA  

**University**  
Université d'Abomey-Calavi (UAC)  

**Institute**  
Institut de Formation et de Recherche en Informatique (IFRI)  

**Diploma**  
Master in Computer Science  
Option *Systèmes d'Informations et Réseaux Informatiques*  

**Research theme**  
Classification des insectes ravageurs en imagerie hyperspectrale en utilisant les méthodes de rang faible  

---

Code accompanying the master's thesis on insect species recognition with low-rank methods applied to raw push-broom spatio-spectral images (XIMEA / IMEC CMV2K-LS150, 192 bands).

Two classifiers are studied

- **LR-GMM** — low-rank projection followed by Gaussian mixture models, with separate VIS and NIR experts
- **LRSC** — geometric classification by reconstruction residual onto class subspaces

The scripts also cover exploratory analysis (VIS vs NIR quality, optimal rank) and the final comparative evaluation used in the thesis.

Repository linked from the thesis appendix  
https://github.com/mouhsinou/low_rank_classification.git

---

## Dataset

Data are not included in this repository. Download them from Zenodo

https://zenodo.org/records/14004272

Expected layout next to this repository (or adjust the paths in each script)

```text
Butterfly-classification-spatio-spectral/
├── common_helpers.py          # VIS / NIR test split (source of truth)
└── dataset_spatio_spectral/
    ├── datacube/              # reference hyperspectral cubes (training)
    │   ├── AE/  AO/  DC/  HM/
    └── classification_test/   # raw BMP images (evaluation)
        ├── species1/  …       # HM
        ├── species4/  …       # DC
        ├── species7/  …       # AO
        └── species10/ …       # AE
```

**Test protocol** — 160 images (80 VIS + 80 NIR), 20 of each domain per species. The mapping is defined in `common_helpers.py` and loaded by `butterfly_splits.py`. The remaining BMP files in `classification_test` are outside the evaluation protocol.

**Species codes**

| Code | Folder     | Species              |
|------|------------|----------------------|
| HM   | species1   | *Hypolimnas misippus* |
| DC   | species4   | *Danaus chrysippus*   |
| AO   | species7   | *Amauris ochlea*      |
| AE   | species10  | *Acraea egina*        |

---

## Requirements

```bash
pip install numpy scipy scikit-learn matplotlib pillow spectral
```

Python 3.10+ recommended.

---

## Repository contents

| Script | Role |
|--------|------|
| `butterfly_splits.py` | Loads the VIS/NIR split from `common_helpers.py` and exposes helpers (`image_domain`, `is_test_image`, `split_counts`). Used by all other scripts. |
| `diagnostic_final_pushbroom.py` | VIS vs NIR diagnostic on raw images (SNR, inter-species variance, spectral quality of the push-broom acquisition). |
| `rank_optimal.py` | Finds the optimal reduction rank on reference cubes with Fisher and normalized Bhattacharyya criteria (knee detection). |
| `approche_MLR_GMM_Scientific_Optimal.py` | Standalone LR-GMM pipeline (RPCA cleaning, VIS rank 4 / NIR expert, GMM per species). |
| `approche_MLR_LRSC_Geometric.py` | Standalone LRSC pipeline (class subspaces, classification by geometric residual). |
| `nir_lowrank_sweep.py` | Sweep of strictly low-rank NIR variants for LR-GMM (rank, GMM components, projection, band selection). |
| `evaluation.py` | Main evaluation script — trains LR-GMM and LRSC, reports accuracy / precision / recall / F1, confusion matrices, training and inference times, and comparison figures. |

Suggested reading / run order for reproducing the thesis analyses

1. `butterfly_splits.py` — check the 160-image protocol  
2. `diagnostic_final_pushbroom.py` — VIS / NIR characterisation  
3. `rank_optimal.py` — choose reduction ranks  
4. `approche_MLR_GMM_Scientific_Optimal.py` / `approche_MLR_LRSC_Geometric.py` — individual models  
5. `nir_lowrank_sweep.py` — optional NIR configuration study  
6. `evaluation.py` — final comparison

---

## Usage

Place this repository and the dataset folder as siblings, then from the repository root

```bash
# Verify the test split
python butterfly_splits.py

# VIS / NIR diagnostic
python diagnostic_final_pushbroom.py

# Optimal rank on reference cubes
python rank_optimal.py

# Individual classifiers (update the data_root path inside the scripts if needed)
python approche_MLR_GMM_Scientific_Optimal.py
python approche_MLR_LRSC_Geometric.py

# NIR low-rank sweep for LR-GMM
python nir_lowrank_sweep.py

# Full evaluation and figures
python evaluation.py --data_root ./Butterfly-classification-spatio-spectral/dataset_spatio_spectral
```

By default, several scripts look for

```text
./Butterfly-classification-spatio-spectral/dataset_spatio_spectral
```

relative to the working directory. Point `--data_root` (or the path in `if __name__ == "__main__"`) to your local copy of the Zenodo dataset.

---

## Method sketch

**Preprocessing (raw BMP)**  
Artefact row removal (push-broom), spectralon white-reference normalisation, spatial Gaussian smoothing, optional butterfly mask.

**LR-GMM**  
Per domain (VIS / NIR), low-rank cleaning (truncated SVD / RPCA-style), projection onto a low-dimensional subspace, then a GMM per species. Prediction combines the VIS and NIR experts with Fisher-like band weights.

**LRSC**  
A low-rank subspace is learned per species and domain. A test spectrum is assigned to the class with the smallest reconstruction residual.

Typical ranks used in the final evaluation are VIS rank 4 and NIR rank 2 (LRSC) or 4 (LR-GMM), consistent with `rank_optimal.py`.

---

## Citation

If you use this code, please cite the associated master's thesis and the Zenodo dataset above.
