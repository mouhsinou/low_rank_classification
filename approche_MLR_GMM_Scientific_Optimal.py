import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from scipy.ndimage import gaussian_filter1d
import warnings

from butterfly_splits import FOLDER_TO_SP, image_domain, is_test_image, split_counts

# --- Configuration ---
SPECIES_MAP = {"AE": "Agraulis Egistus", "AO": "Agraulis Olivia",
               "DC": "Dione Ceylon", "HM": "Heliconius Melpomene"}
SPECTRALON_COLS = {"HM": (250, 800), "DC": (250, 800), "AO": (200, 500), "AE": (100, 450)}
N_BANDS = 192
N_SP_LINES = 5
COMPONENTS_PER_SP = {"HM": 3, "DC": 4, "AO": 4, "AE": 3}

N_VIS_BANDS = 64              # bandes 0–63  (470–700 nm, capteur IMEC CMV2K-LS150)
N_NIR_BANDS = 128             # bandes 64–191 (700–900 nm)
VIS_BANDS = range(0, N_VIS_BANDS)
NIR_BANDS = range(N_VIS_BANDS, N_BANDS)

def load_cube_data(cube_dir):
    import spectral
    hdr_path = next(cube_dir.glob("*.hdr"))
    mask_path = next(cube_dir.glob("*_mask.npy"))
    cube = spectral.open_image(str(hdr_path)).load().astype(np.float32)
    mask = np.load(str(mask_path))
    return cube[mask.astype(bool)]

def decode_bmp_to_reflectance(bmp_path, sp_cols):
    raw = np.asarray(Image.open(bmp_path), dtype=np.float64)
    cleaned = np.delete(raw, np.s_[324:444], axis=0)[4:-4, :]
    sb, se = sp_cols
    refl = np.zeros((N_BANDS, cleaned.shape[1]))
    for b in range(N_BANDS):
        rows = cleaned[b*N_SP_LINES:(b+1)*N_SP_LINES, :]
        white_ref = np.mean(np.sort(rows[:, sb:se].flatten())[-50:])
        refl[b, :] = rows.mean(axis=0) / (white_ref if white_ref > 0 else 1.0)
    
    refl = np.clip(refl, 0.0, 1.5)
    for b in range(N_BANDS):
        refl[b, :] = gaussian_filter1d(refl[b, :], sigma=2.0)
    return refl

# --- RPCA Fast ---
def rpca_fast(X, rank=15, max_iter=5):
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    s[rank:] = 0
    return (U[:, :rank] * s[:rank]) @ Vh[:rank, :]

# --- LR-GMM Scientific Optimal ---
class ScientificOptimalGMM:
    def __init__(self):
        self.models_vis = {} 
        self.models_nir = {} 
        self.species_list = sorted(list(SPECIES_MAP.keys()))
        self.band_weights = None

    def fit(self, X_list):
        # Global weights for Fisher
        all_means = [np.mean(X, axis=0) for X in X_list]
        var_between = np.var(all_means, axis=0)
        self.band_weights = var_between / (np.sum(var_between) + 1e-9)
        
        for i, sp in enumerate(self.species_list):
            X_sp = X_list[i]
            sub = X_sp[::max(1, len(X_sp)//5000)]
            
            # --- 1. TRAIN VIS EXPERT (Rank 4) ---
            X_vis = sub[:, VIS_BANDS]
            L_vis = rpca_fast(X_vis, rank=10) # RPCA slightly higher to clean
            mu_vis = np.mean(L_vis, axis=0)
            U, S, Vh = np.linalg.svd(L_vis - mu_vis, full_matrices=False)
            r_vis = 4 # SCIENTIFIC OPTIMAL
            U_vis = Vh[:r_vis, :].T
            Y_vis = (L_vis - mu_vis) @ U_vis
            gmm_vis = GaussianMixture(n_components=COMPONENTS_PER_SP[sp], covariance_type='full', random_state=42, reg_covar=1e-3)
            gmm_vis.fit(Y_vis)
            
            self.models_vis[sp] = []
            for k in range(gmm_vis.n_components):
                mu_1D = mu_vis + (U_vis @ gmm_vis.means_[k])
                var_1D = np.diag(U_vis @ gmm_vis.covariances_[k] @ U_vis.T) + 1e-3
                self.models_vis[sp].append({"mean": mu_1D, "var": var_1D, "alpha": gmm_vis.weights_[k]})

            # --- 2. TRAIN NIR EXPERT (Rank 2) ---
            X_nir = sub[:, NIR_BANDS]
            L_nir = rpca_fast(X_nir, rank=8)
            mu_nir = np.mean(L_nir, axis=0)
            U, S, Vh = np.linalg.svd(L_nir - mu_nir, full_matrices=False)
            r_nir = 2 # SCIENTIFIC OPTIMAL
            U_nir = Vh[:r_nir, :].T
            Y_nir = (L_nir - mu_nir) @ U_nir
            gmm_nir = GaussianMixture(n_components=COMPONENTS_PER_SP[sp], covariance_type='full', random_state=42, reg_covar=1e-3)
            gmm_nir.fit(Y_nir)
            
            self.models_nir[sp] = []
            for k in range(gmm_nir.n_components):
                mu_1D = mu_nir + (U_nir @ gmm_nir.means_[k])
                var_1D = np.diag(U_nir @ gmm_nir.covariances_[k] @ U_nir.T) + 1e-3
                self.models_nir[sp].append({"mean": mu_1D, "var": var_1D, "alpha": gmm_nir.weights_[k]})
                
            print(f"    - {sp} trained (VIS r=4, NIR r=2)")

    def predict_image(self, refl, mask, bmp_name, folder):
        log_likelihoods = {sp: 0.0 for sp in self.species_list}
        domain = image_domain(folder, bmp_name)
        if domain == "VIS":
            active_bands, active_models, offset = VIS_BANDS, self.models_vis, 0
        elif domain == "NIR":
            active_bands, active_models, offset = NIR_BANDS, self.models_nir, N_VIS_BANDS
        else:
            return "Unknown"

        for b in active_bands:
            m = mask[b*N_SP_LINES:(b+1)*N_SP_LINES, :].any(axis=0)
            if m.sum() < 5: continue
            pixels_b = refl[b, m]
            w_b = self.band_weights[b]
            b_idx = b - offset
            for sp in self.species_list:
                lik_b = np.zeros_like(pixels_b)
                for cluster in active_models[sp]:
                    mu, var, alpha = cluster["mean"][b_idx], cluster["var"][b_idx], cluster["alpha"]
                    p = (1.0 / np.sqrt(2 * np.pi * var)) * np.exp(-0.5 * ((pixels_b - mu)**2) / var)
                    lik_b += alpha * p
                log_likelihoods[sp] += np.sum(w_b * np.log(np.maximum(lik_b, 1e-50)))
        
        return max(log_likelihoods, key=log_likelihoods.get)

def run_scientific_pipeline(data_root):
    data_root = Path(data_root)
    cube_base = data_root / "datacube"
    test_dir = data_root / "classification_test"
    
    print("[1/3] Loading Reference Cubes...")
    X_list = [np.vstack([load_cube_data(d) for d in (cube_base / sp).glob("cube *")]) for sp in sorted(SPECIES_MAP.keys())]

    print("[2/3] Training Scientific Optimal models (VIS r=4, NIR r=2)...")
    model = ScientificOptimalGMM()
    model.fit(X_list)

    sc = split_counts()
    print(f"[3/3] Testing on Raw BMPs ({sc['total']} images: "
          f"{sc['vis']} VIS + {sc['nir']} NIR)...")
    y_true, y_pred = [], []
    for folder, true_sp in FOLDER_TO_SP.items():
        fp = test_dir / folder
        for bmp in sorted(fp.glob("*.bmp")):
            if not is_test_image(folder, bmp.name):
                continue
            mask_path = fp / (bmp.name + "_mask.npy")
            if not mask_path.exists(): continue
            try:
                refl = decode_bmp_to_reflectance(str(bmp), SPECTRALON_COLS[true_sp])
                mask = np.load(str(mask_path))
                pred = model.predict_image(refl, mask, bmp.name, folder)
                if pred != "Unknown":
                    y_true.append(true_sp); y_pred.append(pred)
            except: pass

    print("\n--- SCIENTIFIC OPTIMAL LR-GMM RESULTS ---")
    print(classification_report(y_true, y_pred, zero_division=0))
    acc = accuracy_score(y_true, y_pred)
    print(f"Global Accuracy (Scientific Optimal): {acc*100:.1f}%")
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=sorted(SPECIES_MAP.keys())).plot(cmap="viridis")
    plt.title(f"Scientific Optimal (VIS r=4, NIR r=2) - Acc: {acc*100:.1f}%")
    plt.savefig("cm_scientific_optimal.png")

if __name__ == "__main__":
    run_scientific_pipeline("/Users/Zhuanz/Desktop/MSN/Memoir/code/Butterfly-classification-spatio-spectral/dataset_spatio_spectral")
