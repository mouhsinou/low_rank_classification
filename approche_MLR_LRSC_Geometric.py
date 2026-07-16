import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from scipy.ndimage import gaussian_filter1d
import warnings

from butterfly_splits import FOLDER_TO_SP, image_domain, is_test_image, split_counts

# --- Configuration ---
SPECIES_MAP = {"AE": "Agraulis Egistus", "AO": "Agraulis Olivia", "DC": "Dione Ceylon", "HM": "Heliconius Melpomene"}
SPECTRALON_COLS = {"HM": (250, 800), "DC": (250, 800), "AO": (200, 500), "AE": (100, 450)}
N_BANDS = 192
N_SP_LINES = 5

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
        patch = cleaned[b*N_SP_LINES:(b+1)*N_SP_LINES, :]
        white_ref = np.mean(np.sort(patch[:, sb:se].flatten())[-50:])
        refl[b, :] = patch.mean(axis=0) / (white_ref if white_ref > 0 else 1.0)
    refl = np.clip(refl, 0.0, 1.5)
    for b in range(N_BANDS):
        refl[b, :] = gaussian_filter1d(refl[b, :], sigma=2.0)
    return refl

# --- LRSC Geometric Classifier ---
class GeometricLRSC:
    def __init__(self, vis_rank=4, nir_rank=2):
        self.bases_vis = {} # Bases for VIS bands (0-63)
        self.bases_nir = {} # Bases for NIR bands (64-191)
        self.means_vis = {}
        self.means_nir = {}
        self.vis_rank = vis_rank
        self.nir_rank = nir_rank
        self.species_list = sorted(list(SPECIES_MAP.keys()))
        self.band_weights = None

    def fit(self, X_list):
        # Fisher-like band weights
        all_means = [np.mean(X, axis=0) for X in X_list]
        var_between = np.var(all_means, axis=0)
        self.band_weights = var_between / (np.sum(var_between) + 1e-9)

        for i, sp in enumerate(self.species_list):
            X_sp = X_list[i]
            # --- VIS Basis ---
            X_vis = X_sp[:, VIS_BANDS]
            mu_vis = np.mean(X_vis, axis=0)
            self.means_vis[sp] = mu_vis
            U, S, Vh = np.linalg.svd(X_vis - mu_vis, full_matrices=False)
            self.bases_vis[sp] = Vh[:self.vis_rank, :].T # Subspace Basis
            
            # --- NIR Basis ---
            X_nir = X_sp[:, NIR_BANDS]
            mu_nir = np.mean(X_nir, axis=0)
            self.means_nir[sp] = mu_nir
            U, S, Vh = np.linalg.svd(X_nir - mu_nir, full_matrices=False)
            self.bases_nir[sp] = Vh[:self.nir_rank, :].T # Subspace Basis
            
            print(f"    - Subspace for {sp} computed (VIS r={self.vis_rank}, NIR r={self.nir_rank})")

    def predict_image(self, refl, mask, bmp_name, folder):
        residuals = {sp: 0.0 for sp in self.species_list}
        domain = image_domain(folder, bmp_name)
        if domain == "VIS":
            bands, bases, means, offset = VIS_BANDS, self.bases_vis, self.means_vis, 0
        elif domain == "NIR":
            bands, bases, means, offset = NIR_BANDS, self.bases_nir, self.means_nir, N_VIS_BANDS
        else:
            return "Unknown"

        for b in bands:
            m = mask[b*N_SP_LINES:(b+1)*N_SP_LINES, :].any(axis=0)
            if m.sum() < 5: continue
            pixels_b = refl[b, m] # (N_pixels,)
            w_b = self.band_weights[b]
            b_idx = b - offset
            
            for sp in self.species_list:
                # Local residual on band 'b'
                # In LSC, projection error is sum((y - mu - P(y-mu))^2)
                # But here we do it marginalized band-by-band
                mu_b = means[sp][b_idx]
                basis_b = bases[sp][b_idx, :] # (r,)
                
                # Projection of pixels onto the subspace component of this band
                # Since bases are orthogonal, P = VV.T
                # marginalized projection: dot(y-mu, v) * v
                norm_basis_b = np.sum(basis_b**2)
                centered = pixels_b - mu_b
                projection = (centered * norm_basis_b) # Simplification for 1D marginalized
                # Actually, the marginalized residual is simply:
                # residual = centered^2 * (1 - sum(basis_b^2))
                # Because sum(basis_b^2) is the energy of the subspace in this band.
                res_b = (centered**2) * (1.0 - norm_basis_b + 1e-6)
                residuals[sp] += np.sum(w_b * res_b)
        
        return min(residuals, key=residuals.get)

def run_geometric_pipeline(data_root):
    data_root = Path(data_root)
    cube_base = data_root / "datacube"
    test_dir = data_root / "classification_test"
    
    print("[1/3] Loading Reference Cubes...")
    X_list = [np.vstack([load_cube_data(d) for d in (cube_base / sp).glob("cube *")]) for sp in sorted(SPECIES_MAP.keys())]

    print("[2/3] Training Geometric LRSC models (VIS r=4, NIR r=2)...")
    model = GeometricLRSC(vis_rank=4, nir_rank=2)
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

    print("\n--- GEOMETRIC LRSC RESULTS ---")
    print(classification_report(y_true, y_pred, zero_division=0))
    acc = accuracy_score(y_true, y_pred)
    print(f"Global Accuracy (Geometric LRSC): {acc*100:.1f}%")
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=sorted(SPECIES_MAP.keys())).plot(cmap="plasma")
    plt.title(f"Geometric LRSC (VIS r=4, NIR r=2) - Acc: {acc*100:.1f}%")
    plt.savefig("cm_geometric_lrsc.png")

if __name__ == "__main__":
    run_geometric_pipeline("/Users/Zhuanz/Desktop/MSN/Memoir/code/Butterfly-classification-spatio-spectral/dataset_spatio_spectral")
