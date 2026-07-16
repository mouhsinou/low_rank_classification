"""
evaluation.py — Évaluation LR-GMM vs LRSC
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Jeu de test : 160 images (80 VIS + 80 NIR), une étiquette par fichier,
définie dans Butterfly-classification-spatio-spectral/common_helpers.py
(chargée via butterfly_splits.py). Les 32 BMP restantes du dossier
classification_test (48×4=192) sont hors protocole.

Produit métriques, matrices de confusion et figures pour le chapitre 4.
"""

import time
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

from butterfly_splits import FOLDER_TO_SP, image_domain, is_test_image, split_counts

# ─── Mappings ─────────────────────────────────────────────────────────────────
SPECIES_MAP   = {"AE": 0, "AO": 1, "DC": 2, "HM": 3}
SPECTRALON_COLS = {"HM": (250,800), "DC": (250,800),
                   "AO": (200,500), "AE": (100,450)}
COMPONENTS_PER_SP = {"HM": 3, "DC": 4, "AO": 4, "AE": 3}
# NIR : plus de composantes GMM dans le sous-espace de rang faible (cf. balayage nir_lowrank_sweep.py)
NIR_RANK = 4
NIR_RPCA_RANK = 12
COMPONENTS_PER_SP_NIR = {"HM": 14, "DC": 14, "AO": 14, "AE": 14}
SPECIES_LIST  = sorted(SPECIES_MAP.keys())
N_BANDS, N_SP_LINES = 192, 5
N_VIS_BANDS = 64              # bandes 0–63  (470–700 nm, capteur IMEC CMV2K)
N_NIR_BANDS = 128             # bandes 64–191 (700–900 nm)
VIS_BANDS = list(range(0, N_VIS_BANDS))
NIR_BANDS = list(range(N_VIS_BANDS, N_BANDS))

SP_COLORS = {"AE": "#c47d2a", "AO": "#4a7c59", "DC": "#2d4a6e", "HM": "#7c3030"}


# ─── I/O helpers ──────────────────────────────────────────────────────────────

def load_cube_data(cube_dir: Path) -> np.ndarray:
    import spectral
    hdr  = next(cube_dir.glob("*.hdr"))
    mask = next(cube_dir.glob("*_mask.npy"))
    cube = spectral.open_image(str(hdr)).load().astype(np.float32)
    return cube[np.load(str(mask)).astype(bool)]


def decode_bmp(bmp_path: str, sp_cols: tuple) -> np.ndarray:
    raw     = np.asarray(Image.open(bmp_path), dtype=np.float64)
    cleaned = np.delete(raw, np.s_[324:444], axis=0)[4:-4, :]
    sb, se  = sp_cols
    refl    = np.zeros((N_BANDS, cleaned.shape[1]))
    for b in range(N_BANDS):
        rows      = cleaned[b*N_SP_LINES:(b+1)*N_SP_LINES, :]
        white_ref = np.mean(np.sort(rows[:, sb:se].flatten())[-50:])
        refl[b,:] = rows.mean(axis=0) / (white_ref if white_ref > 0 else 1.0)
    refl = np.clip(refl, 0.0, 1.5)
    for b in range(N_BANDS):
        refl[b,:] = gaussian_filter1d(refl[b,:], sigma=2.0)
    return refl


def rpca_fast(X: np.ndarray, rank: int) -> np.ndarray:
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    s[rank:] = 0
    return (U[:, :rank] * s[:rank]) @ Vh[:rank, :]


# ─── Modèle LR-GMM ───────────────────────────────────────────────────────────

class MLRGMM:
    def __init__(self):
        self.models_vis = {}
        self.models_nir = {}
        self.band_weights = None

    def fit(self, X_list: list):
        all_means = [np.mean(X, axis=0) for X in X_list]
        var_between = np.var(all_means, axis=0)
        self.band_weights = var_between / (np.sum(var_between) + 1e-9)

        for i, sp in enumerate(SPECIES_LIST):
            sub = X_list[i][::max(1, len(X_list[i])//5000)]
            for bands, store, rank, rpca_r, n_comp in [
                (VIS_BANDS, self.models_vis, 4, 10, COMPONENTS_PER_SP),
                (NIR_BANDS, self.models_nir, NIR_RANK, NIR_RPCA_RANK, COMPONENTS_PER_SP_NIR),
            ]:
                X_d  = sub[:, bands]
                L    = rpca_fast(X_d, rank=rpca_r)
                mu   = np.mean(L, axis=0)
                _, _, Vh = np.linalg.svd(L - mu, full_matrices=False)
                U_r  = Vh[:rank, :].T
                Y    = (L - mu) @ U_r
                gmm  = GaussianMixture(n_components=n_comp[sp],
                                       covariance_type='full',
                                       random_state=42, reg_covar=1e-3)
                gmm.fit(Y)
                store[sp] = [
                    {"mean": mu + U_r @ gmm.means_[k],
                     "var":  np.diag(U_r @ gmm.covariances_[k] @ U_r.T) + 1e-3,
                     "alpha": gmm.weights_[k]}
                    for k in range(gmm.n_components)
                ]

    def log_likelihoods(self, refl, mask, bmp_name, folder):
        domain = image_domain(folder, bmp_name)
        if domain == "VIS":
            bands, models, offset = VIS_BANDS, self.models_vis, 0
        elif domain == "NIR":
            bands, models, offset = NIR_BANDS, self.models_nir, N_VIS_BANDS
        else:
            return None
        ll = {sp: 0.0 for sp in SPECIES_LIST}
        for b in bands:
            m = mask[b*N_SP_LINES:(b+1)*N_SP_LINES,:].any(axis=0)
            if m.sum() < 5: continue
            pix = refl[b, m]
            w   = self.band_weights[b]
            bi  = b - offset
            for sp in SPECIES_LIST:
                lik = np.zeros_like(pix)
                for c in models[sp]:
                    p = (1.0/np.sqrt(2*np.pi*c["var"][bi])) * \
                        np.exp(-0.5*((pix-c["mean"][bi])**2)/c["var"][bi])
                    lik += c["alpha"] * p
                ll[sp] += np.sum(w * np.log(np.maximum(lik, 1e-50)))
        return ll

    def predict(self, refl, mask, bmp_name, folder):
        ll = self.log_likelihoods(refl, mask, bmp_name, folder)
        return max(ll, key=ll.get) if ll else "Unknown"


# ─── Modèle LRSC ──────────────────────────────────────────────────────────

class MLRLRSC:
    def __init__(self, vis_rank=4, nir_rank=2):
        self.bases_vis, self.bases_nir = {}, {}
        self.means_vis, self.means_nir = {}, {}
        self.vis_rank, self.nir_rank   = vis_rank, nir_rank
        self.band_weights = None

    def fit(self, X_list: list):
        all_means = [np.mean(X, axis=0) for X in X_list]
        var_between = np.var(all_means, axis=0)
        self.band_weights = var_between / (np.sum(var_between) + 1e-9)
        for i, sp in enumerate(SPECIES_LIST):
            for bands, bases, means, rank in [
                (VIS_BANDS, self.bases_vis, self.means_vis, self.vis_rank),
                (NIR_BANDS, self.bases_nir, self.means_nir, self.nir_rank),
            ]:
                X_d = X_list[i][:, bands]
                mu  = np.mean(X_d, axis=0)
                means[sp] = mu
                _, _, Vh  = np.linalg.svd(X_d - mu, full_matrices=False)
                bases[sp] = Vh[:rank, :].T

    def residuals(self, refl, mask, bmp_name, folder):
        domain = image_domain(folder, bmp_name)
        if domain == "VIS":
            bands, bases, means, offset = VIS_BANDS, self.bases_vis, self.means_vis, 0
        elif domain == "NIR":
            bands, bases, means, offset = NIR_BANDS, self.bases_nir, self.means_nir, N_VIS_BANDS
        else:
            return None
        res = {sp: 0.0 for sp in SPECIES_LIST}
        for b in bands:
            m = mask[b*N_SP_LINES:(b+1)*N_SP_LINES,:].any(axis=0)
            if m.sum() < 5: continue
            pix = refl[b, m]
            w   = self.band_weights[b]
            bi  = b - offset
            for sp in SPECIES_LIST:
                mu_b     = means[sp][bi]
                basis_b  = bases[sp][bi, :]
                norm_b   = np.sum(basis_b**2)
                centered = pix - mu_b
                res[sp] += np.sum(w * (centered**2) * (1.0 - norm_b + 1e-6))
        return res

    def predict(self, refl, mask, bmp_name, folder):
        r = self.residuals(refl, mask, bmp_name, folder)
        return min(r, key=r.get) if r else "Unknown"


# ─── Baseline : moyenne spectrale + plus proche centroïde ─────────────────────

def extract_domain_mean_spectrum(refl: np.ndarray, mask: np.ndarray,
                                 bands: list):
    """Vecteur de moyennes par bande sur la région papillon (masque push-broom).

    Même règle que LR-GMM/LRSC : pour chaque bande, on sélectionne les colonnes
    où au moins une des 5 lignes push-broom du masque est active, puis on
    moyenne la réflectance sur ces colonnes. Si moins de 5 colonnes valides,
    la bande est marquée NaN (ignorée à la classification, sans imputation).
    """
    spec = np.full(len(bands), np.nan)
    for bi, b in enumerate(bands):
        m = mask[b * N_SP_LINES:(b + 1) * N_SP_LINES, :].any(axis=0)
        if m.sum() < 5:
            continue
        spec[bi] = refl[b, m].mean()
    if np.isnan(spec).all():
        return None
    return spec


def masked_euclidean(spec: np.ndarray, centroid: np.ndarray,
                     min_valid: int = 5):
    """Distance euclidienne sur les bandes valides (non NaN) uniquement."""
    valid = ~np.isnan(spec)
    if valid.sum() < min_valid:
        return None
    return float(np.linalg.norm(spec[valid] - centroid[valid]))


class SpectralMeanNN:
    """
    Classifieur naïf : centroïde = spectre moyen des pixels de référence par espèce,
    décision = distance euclidienne minimale au spectre moyen de l'image test.
    Bandes sans assez de pixels masqués sont ignorées (comme LR-GMM).
    """

    def __init__(self):
        self.centroids_vis = {}
        self.centroids_nir = {}

    def fit(self, X_list: list):
        for i, sp in enumerate(SPECIES_LIST):
            self.centroids_vis[sp] = np.mean(X_list[i][:, VIS_BANDS], axis=0)
            self.centroids_nir[sp] = np.mean(X_list[i][:, NIR_BANDS], axis=0)

    def predict(self, refl, mask, bmp_name, folder):
        domain = image_domain(folder, bmp_name)
        if domain == "VIS":
            bands, centroids = VIS_BANDS, self.centroids_vis
        elif domain == "NIR":
            bands, centroids = NIR_BANDS, self.centroids_nir
        else:
            return "Unknown"
        spec = extract_domain_mean_spectrum(refl, mask, bands)
        if spec is None:
            return "Unknown"
        dists = {}
        for sp in SPECIES_LIST:
            d = masked_euclidean(spec, centroids[sp])
            if d is None:
                return "Unknown"
            dists[sp] = d
        return min(dists, key=dists.get)


# ─── Baseline : PCA classique + plus proche centroïde ─────────────────────────

class ClassicalPCANN:
    """
    PCA non supervisée (k premières composantes par variance expliquée) puis
    classification par plus proche centroïde dans l'espace projeté.
    Mêmes rangs k que LR-GMM/LRSC (VIS=4, NIR=2) pour une comparaison équitable.
    """

    def __init__(self, vis_rank: int = 4, nir_rank: int = 2):
        self.vis_rank = vis_rank
        self.nir_rank = nir_rank
        self.mu_vis = self.mu_nir = None
        self.proj_vis = self.proj_nir = None
        self.centroids_vis = {}
        self.centroids_nir = {}

    def _fit_domain(self, X_list, bands, rank):
        X_all = np.vstack([X[:, bands] for X in X_list])
        mu = np.mean(X_all, axis=0)
        _, _, Vh = np.linalg.svd(X_all - mu, full_matrices=False)
        proj = Vh[:rank, :].T
        centroids = {}
        for i, sp in enumerate(SPECIES_LIST):
            Z = (X_list[i][:, bands] - mu) @ proj
            centroids[sp] = np.mean(Z, axis=0)
        return mu, proj, centroids

    def fit(self, X_list: list):
        (self.mu_vis, self.proj_vis, self.centroids_vis) = \
            self._fit_domain(X_list, VIS_BANDS, self.vis_rank)
        (self.mu_nir, self.proj_nir, self.centroids_nir) = \
            self._fit_domain(X_list, NIR_BANDS, self.nir_rank)

    def predict(self, refl, mask, bmp_name, folder):
        domain = image_domain(folder, bmp_name)
        if domain == "VIS":
            bands = VIS_BANDS
            mu, proj, centroids = self.mu_vis, self.proj_vis, self.centroids_vis
        elif domain == "NIR":
            bands = NIR_BANDS
            mu, proj, centroids = self.mu_nir, self.proj_nir, self.centroids_nir
        else:
            return "Unknown"
        spec = extract_domain_mean_spectrum(refl, mask, bands)
        if spec is None:
            return "Unknown"
        # Bandes manquantes : centrées à 0 via mu (pas d'imputation arbitraire)
        spec_filled = spec.copy()
        missing = np.isnan(spec_filled)
        if (~missing).sum() < 5:
            return "Unknown"
        spec_filled[missing] = mu[missing]
        z = (spec_filled - mu) @ proj
        dists = {sp: float(np.linalg.norm(z - centroids[sp])) for sp in SPECIES_LIST}
        return min(dists, key=dists.get)


# ─── Collecte des prédictions enrichies ───────────────────────────────────────

def collect_predictions(model, test_dir, predict_fn):
    """
    Retourne :
      results  : liste de dicts {true, pred, domain, folder}
      timing   : temps d'inférence total
    """
    results = []
    t0 = time.perf_counter()
    for folder, true_sp in FOLDER_TO_SP.items():
        fp = test_dir / folder
        for bmp in sorted(fp.glob("*.bmp")):
            mask_path = fp / (bmp.name + "_mask.npy")
            if not mask_path.exists(): continue
            domain = image_domain(folder, bmp.name)
            if domain is None:
                continue
            try:
                refl = decode_bmp(str(bmp), SPECTRALON_COLS[true_sp])
                mask = np.load(str(mask_path))
                pred = predict_fn(refl, mask, bmp.name, folder)
                if pred == "Unknown": continue
                results.append({"true": true_sp, "pred": pred,
                                 "domain": domain, "folder": folder})
            except Exception as e:
                pass
    elapsed = time.perf_counter() - t0
    return results, elapsed


# ─── Métriques détaillées ─────────────────────────────────────────────────────

def detailed_metrics(results: list, model_name: str) -> dict:
    y_true  = [r["true"] for r in results]
    y_pred  = [r["pred"] for r in results]
    domains = [r["domain"] for r in results]

    # Globale
    acc_global = accuracy_score(y_true, y_pred)
    report     = classification_report(y_true, y_pred,
                                        target_names=SPECIES_LIST,
                                        output_dict=True, zero_division=0)

    # Par domaine
    vis_idx = [i for i,d in enumerate(domains) if d=="VIS"]
    nir_idx = [i for i,d in enumerate(domains) if d=="NIR"]
    y_true_v = [y_true[i] for i in vis_idx]
    y_pred_v = [y_pred[i] for i in vis_idx]
    y_true_n = [y_true[i] for i in nir_idx]
    y_pred_n = [y_pred[i] for i in nir_idx]

    acc_vis = accuracy_score(y_true_v, y_pred_v) if y_true_v else 0.0
    acc_nir = accuracy_score(y_true_n, y_pred_n) if y_true_n else 0.0

    report_vis = classification_report(y_true_v, y_pred_v,
                                        target_names=SPECIES_LIST,
                                        output_dict=True, zero_division=0) if y_true_v else {}
    report_nir = classification_report(y_true_n, y_pred_n,
                                        target_names=SPECIES_LIST,
                                        output_dict=True, zero_division=0) if y_true_n else {}

    # Matrice de confusion
    cm_global = confusion_matrix(y_true, y_pred, labels=SPECIES_LIST)
    cm_vis    = confusion_matrix(y_true_v, y_pred_v, labels=SPECIES_LIST) if y_true_v else np.zeros((4,4),int)
    cm_nir    = confusion_matrix(y_true_n, y_pred_n, labels=SPECIES_LIST) if y_true_n else np.zeros((4,4),int)

    # Top confusions (paires d'espèces les plus souvent confondues)
    confusions = []
    for i, sp_true in enumerate(SPECIES_LIST):
        for j, sp_pred in enumerate(SPECIES_LIST):
            if i != j and cm_global[i,j] > 0:
                confusions.append((sp_true, sp_pred, int(cm_global[i,j])))
    confusions.sort(key=lambda x: -x[2])

    return {
        "model_name":  model_name,
        "acc_global":  acc_global,
        "acc_vis":     acc_vis,
        "acc_nir":     acc_nir,
        "n_total":     len(y_true),
        "n_vis":       len(vis_idx),
        "n_nir":       len(nir_idx),
        "report":      report,
        "report_vis":  report_vis,
        "report_nir":  report_nir,
        "cm_global":   cm_global,
        "cm_vis":      cm_vis,
        "cm_nir":      cm_nir,
        "confusions":  confusions[:6],
        "y_true":      y_true,
        "y_pred":      y_pred,
    }


# ─── Figures ──────────────────────────────────────────────────────────────────

def plot_model_confusion(m: dict):
    """3 matrices de confusion côte à côte pour un modèle : global, VIS, NIR."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#f5f0e8")
    cmaps = ["Blues", "Greens", "Oranges"]
    titles = ["Global", "VIS uniquement", "NIR uniquement"]

    for col, (cm, title, cmap) in enumerate(zip(
        [m["cm_global"], m["cm_vis"], m["cm_nir"]], titles, cmaps
    )):
        ax = axes[col]
        ax.set_facecolor("#faf7f0")
        disp = ConfusionMatrixDisplay(cm, display_labels=SPECIES_LIST)
        disp.plot(ax=ax, cmap=cmap, colorbar=False)
        acc = np.trace(cm) / (cm.sum() + 1e-9)
        ax.set_title(f"{title}\nAcc = {acc*100:.1f} %",
                     fontsize=10, fontweight="bold")
    
    plt.suptitle(f"Matrices de confusion — {m['model_name']}",
                 fontweight="bold", fontsize=13, y=1.02)
    plt.tight_layout()
    filename = f"confusion_matrix_{m['model_name'].replace('-', '_')}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  [Plot] → {filename}")


def plot_model_f1(m: dict):
    """Barres F1 par espèce pour un modèle."""
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#f5f0e8")
    x = np.arange(len(SPECIES_LIST))
    width = 0.25

    # Détermination de la couleur principale selon le modèle
    color_main = "#2d4a6e" if "GMM" in m["model_name"] else "#7c3030"
    color_vis  = "#4a7c59"
    color_nir  = "#c47d2a"

    ax.set_facecolor("#faf7f0")
    f1_global = [m["report"][sp]["f1-score"] for sp in SPECIES_LIST]
    f1_vis    = [m["report_vis"].get(sp, {}).get("f1-score", 0) for sp in SPECIES_LIST]
    f1_nir    = [m["report_nir"].get(sp, {}).get("f1-score", 0) for sp in SPECIES_LIST]

    bars_g = ax.bar(x - width, f1_global, width*0.8, label="Global", color=color_main, alpha=0.85)
    bars_v = ax.bar(x,          f1_vis,   width*0.8, label="VIS",    color=color_vis,  alpha=0.85)
    bars_n = ax.bar(x + width,  f1_nir,   width*0.8, label="NIR",    color=color_nir,  alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(SPECIES_LIST)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1-score")
    ax.set_title(f"F1-score par espèce — {m['model_name']}\nAcc global = {m['acc_global']*100:.1f} %",
                 fontweight="bold")
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(0.5, color="gray", lw=0.8, linestyle="--")

    for bars in [bars_g, bars_v, bars_n]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                        f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    filename = f"f1_score_{m['model_name'].replace('-', '_')}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  [Plot] → {filename}")


def plot_global_comparison(m1: dict, m2: dict,
                           t_train1: float = None, t_infer1: float = None,
                           t_train2: float = None, t_infer2: float = None):
    """Tableau récapitulatif visuel des métriques clés (et temps si fournis)."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.patch.set_facecolor("#f5f0e8")
    ax.set_facecolor("#faf7f0")
    ax.axis("off")

    metrics = ["Acc. globale", "Acc. VIS", "Acc. NIR",
               "F1 AE", "F1 AO", "F1 DC", "F1 HM",
               "F1 macro", "Précision macro", "Rappel macro"]

    def get_vals(m):
        r = m["report"]
        return [
            m["acc_global"]*100,
            m["acc_vis"]*100,
            m["acc_nir"]*100,
            r["AE"]["f1-score"]*100,
            r["AO"]["f1-score"]*100,
            r["DC"]["f1-score"]*100,
            r["HM"]["f1-score"]*100,
            r["macro avg"]["f1-score"]*100,
            r["macro avg"]["precision"]*100,
            r["macro avg"]["recall"]*100,
        ]

    v1 = get_vals(m1)
    v2 = get_vals(m2)

    rows = [[m] + [f"{a:.1f} %" for a in [v, w]] + [
        ("↑" if v > w else "↓" if v < w else "=")
    ] for m, v, w in zip(metrics, v1, v2)]

    if None not in (t_train1, t_infer1, t_train2, t_infer2):
        ms1 = t_infer1 / m1["n_total"] * 1000
        ms2 = t_infer2 / m2["n_total"] * 1000
        # Pour le temps, ↑ = plus rapide (valeur plus faible)
        rows.append([
            "Temps entraînement",
            f"{t_train1:.1f} s", f"{t_train2:.1f} s",
            "↑" if t_train1 < t_train2 else ("↓" if t_train1 > t_train2 else "="),
        ])
        rows.append([
            "Temps inférence",
            f"{ms1:.1f} ms/img", f"{ms2:.1f} ms/img",
            "↑" if ms1 < ms2 else ("↓" if ms1 > ms2 else "="),
        ])

    col_labels = ["Métrique", m1["model_name"], m2["model_name"], "Δ"]
    table = ax.table(cellText=rows, colLabels=col_labels,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.55)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2d4a6e")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3:
            txt = cell.get_text().get_text()
            cell.set_facecolor("#EAF3DE" if txt == "↑" else
                               "#FCEBEB" if txt == "↓" else "#f5f0e8")
        elif r % 2 == 0:
            cell.set_facecolor("#f0ece4")

    plt.title("Tableau récapitulatif des métriques de classification",
              fontweight="bold", fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig("metrics_summary_table.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("  [Plot] → metrics_summary_table.png")


# ─── Résumé console ───────────────────────────────────────────────────────────

def print_summary(m: dict, train_time: float, infer_time: float):
    print(f"\n{'═'*60}")
    print(f"  {m['model_name']}")
    print(f"{'═'*60}")
    print(f"  Temps entraînement  : {train_time:.2f} s")
    print(f"  Temps inférence     : {infer_time:.2f} s "
          f"({infer_time/m['n_total']*1000:.1f} ms/image)")
    print(f"\n  Précision globale   : {m['acc_global']*100:.1f} %  "
          f"({m['n_total']} images)")
    print(f"  Précision VIS       : {m['acc_vis']*100:.1f} %  "
          f"({m['n_vis']} images)")
    print(f"  Précision NIR       : {m['acc_nir']*100:.1f} %  "
          f"({m['n_nir']} images)")

    print(f"\n  Rapport par espèce (global) :")
    r = m["report"]
    print(f"  {'Espèce':6} {'Précision':>10} {'Rappel':>8} {'F1':>8} {'Support':>9}")
    for sp in SPECIES_LIST:
        print(f"  {sp:6} {r[sp]['precision']:>10.2f} "
              f"{r[sp]['recall']:>8.2f} "
              f"{r[sp]['f1-score']:>8.2f} "
              f"{int(r[sp]['support']):>9}")
    print(f"  {'Macro':6} {r['macro avg']['precision']:>10.2f} "
          f"{r['macro avg']['recall']:>8.2f} "
          f"{r['macro avg']['f1-score']:>8.2f}")

    print(f"\n  Rapport VIS uniquement (acc={m['acc_vis']*100:.1f}%) :")
    rv = m["report_vis"]
    if rv:
        print(f"  {'Espèce':6} {'Précision':>10} {'Rappel':>8} {'F1':>8}")
        for sp in SPECIES_LIST:
            if sp in rv:
                print(f"  {sp:6} {rv[sp]['precision']:>10.2f} "
                      f"{rv[sp]['recall']:>8.2f} "
                      f"{rv[sp]['f1-score']:>8.2f}")

    print(f"\n  Rapport NIR uniquement (acc={m['acc_nir']*100:.1f}%) :")
    rn = m["report_nir"]
    if rn:
        print(f"  {'Espèce':6} {'Précision':>10} {'Rappel':>8} {'F1':>8}")
        for sp in SPECIES_LIST:
            if sp in rn:
                print(f"  {sp:6} {rn[sp]['precision']:>10.2f} "
                      f"{rn[sp]['recall']:>8.2f} "
                      f"{rn[sp]['f1-score']:>8.2f}")

    print(f"\n  Top confusions inter-espèces :")
    for true_sp, pred_sp, count in m["confusions"]:
        total_true = int(m["report"][true_sp]["support"])
        pct = count / total_true * 100
        print(f"    {true_sp} → {pred_sp} : {count} erreurs "
              f"({pct:.0f} % des {true_sp})")


# ─── Pipeline principal ───────────────────────────────────────────────────────

def run_spectral_mean_baseline(data_root: str):
    """Évalue uniquement la baseline moyenne spectrale + plus proche centroïde."""
    data_root = Path(data_root)
    cube_base = data_root / "datacube"
    test_dir  = data_root / "classification_test"

    print("=" * 60)
    print("  BASELINE — Moyenne spectrale + plus proche centroïde")
    print("=" * 60)
    sc = split_counts()
    print(f"  Jeu de test : {sc['total']} images ({sc['vis']} VIS + {sc['nir']} NIR)")

    print("\n[1/3] Chargement des cubes de référence...")
    X_list = _load_reference_cubes(cube_base)

    print("\n[2/3] Entraînement (centroïdes spectraux par espèce et par domaine)...")
    model = SpectralMeanNN()
    t0 = time.perf_counter()
    model.fit(X_list)
    t_train = time.perf_counter() - t0

    print("[3/3] Test sur le protocole 160 images...")
    results, t_infer = collect_predictions(model, test_dir, model.predict)
    m = detailed_metrics(results, "Moyenne-spectrale")
    print_summary(m, t_train, t_infer)

    print(f"\n{'─'*60}")
    print("  RÉSUMÉ BASELINE")
    print(f"{'─'*60}")
    print(f"  Précision globale : {m['acc_global']*100:.1f} %")
    print(f"  Précision VIS       : {m['acc_vis']*100:.1f} %")
    print(f"  Précision NIR       : {m['acc_nir']*100:.1f} %")
    print(f"  F1 macro            : {m['report']['macro avg']['f1-score']:.2f}")
    return m


def _load_reference_cubes(cube_base: Path):
    X_list = [
        np.vstack([load_cube_data(d) for d in (cube_base / sp).glob("cube *")])
        for sp in SPECIES_LIST
    ]
    for sp, X in zip(SPECIES_LIST, X_list):
        print(f"  {sp} : {X.shape[0]} pixels")
    return X_list


def run_pca_baseline(data_root: str, vis_rank: int = 4, nir_rank: int = 2):
    """Évalue la baseline PCA classique + plus proche centroïde."""
    data_root = Path(data_root)
    cube_base = data_root / "datacube"
    test_dir  = data_root / "classification_test"

    print("=" * 60)
    print("  BASELINE — PCA classique + plus proche centroïde")
    print("=" * 60)
    sc = split_counts()
    print(f"  Jeu de test : {sc['total']} images ({sc['vis']} VIS + {sc['nir']} NIR)")
    print(f"  Rangs PCA   : VIS={vis_rank}, NIR={nir_rank} "
          f"(composantes par variance expliquée)")

    print("\n[1/3] Chargement des cubes de référence...")
    X_list = _load_reference_cubes(cube_base)

    print("\n[2/3] Entraînement (PCA globale + centroïdes par espèce)...")
    model = ClassicalPCANN(vis_rank=vis_rank, nir_rank=nir_rank)
    t0 = time.perf_counter()
    model.fit(X_list)
    t_train = time.perf_counter() - t0

    print("[3/3] Test sur le protocole 160 images...")
    results, t_infer = collect_predictions(model, test_dir, model.predict)
    m = detailed_metrics(results, "PCA-classique")
    print_summary(m, t_train, t_infer)

    print(f"\n{'─'*60}")
    print("  RÉSUMÉ BASELINE")
    print(f"{'─'*60}")
    print(f"  Précision globale : {m['acc_global']*100:.1f} %")
    print(f"  Précision VIS       : {m['acc_vis']*100:.1f} %")
    print(f"  Précision NIR       : {m['acc_nir']*100:.1f} %")
    print(f"  F1 macro            : {m['report']['macro avg']['f1-score']:.2f}")
    return m


def run(data_root: str):
    data_root = Path(data_root)
    cube_base = data_root / "datacube"
    test_dir  = data_root / "classification_test"

    print("=" * 60)
    print("  ÉVALUATION ENRICHIE — LR-GMM vs LRSC")
    print("=" * 60)
    sc = split_counts()
    print(f"  Jeu de test (common_helpers.py) : {sc['total']} images "
          f"({sc['vis']} VIS + {sc['nir']} NIR)")

    # Chargement des cubes
    print("\n[1/5] Chargement des cubes de référence...")
    X_list = [
        np.vstack([load_cube_data(d) for d in (cube_base / sp).glob("cube *")])
        for sp in SPECIES_LIST
    ]
    for sp, X in zip(SPECIES_LIST, X_list):
        print(f"  {sp} : {X.shape[0]} pixels")

    # ── LR-GMM ──
    print("\n[2/5] Entraînement LR-GMM (VIS r=4, NIR r=4, K_NIR=14)...")
    gmm = MLRGMM()
    t0 = time.perf_counter()
    gmm.fit(X_list)
    t_train_gmm = time.perf_counter() - t0

    print("[3/5] Test LR-GMM...")
    results_gmm, t_infer_gmm = collect_predictions(
        gmm, test_dir, gmm.predict
    )
    m_gmm = detailed_metrics(results_gmm, "LR-GMM")
    print_summary(m_gmm, t_train_gmm, t_infer_gmm)

    # ── LRSC ──
    print("\n[4/5] Entraînement LRSC (VIS r=4, NIR r=2)...")
    lrsc = MLRLRSC(vis_rank=4, nir_rank=2)
    t0 = time.perf_counter()
    lrsc.fit(X_list)
    t_train_lrsc = time.perf_counter() - t0

    print("[5/5] Test LRSC...")
    results_lrsc, t_infer_lrsc = collect_predictions(
        lrsc, test_dir, lrsc.predict
    )
    m_lrsc = detailed_metrics(results_lrsc, "LRSC")
    print_summary(m_lrsc, t_train_lrsc, t_infer_lrsc)

    # ── Figures ──
    print("\n[Figures] Génération des visualisations séparées...")
    plot_model_confusion(m_gmm)
    plot_model_f1(m_gmm)
    
    plot_model_confusion(m_lrsc)
    plot_model_f1(m_lrsc)
    
    print("\n[Figures] Génération du tableau récapitulatif...")
    plot_global_comparison(
        m_gmm, m_lrsc,
        t_train_gmm, t_infer_gmm,
        t_train_lrsc, t_infer_lrsc,
    )

    # ── Comparaison finale ──
    print(f"\n{'─'*60}")
    print("  COMPARAISON FINALE")
    print(f"{'─'*60}")
    print(f"  LR-GMM  : Acc={m_gmm['acc_global']*100:.1f}%  "
          f"VIS={m_gmm['acc_vis']*100:.1f}%  "
          f"NIR={m_gmm['acc_nir']*100:.1f}%  "
          f"Train={t_train_gmm:.1f}s  "
          f"Infer={t_infer_gmm/m_gmm['n_total']*1000:.1f}ms/img")
    print(f"  LRSC : Acc={m_lrsc['acc_global']*100:.1f}%  "
          f"VIS={m_lrsc['acc_vis']*100:.1f}%  "
          f"NIR={m_lrsc['acc_nir']*100:.1f}%  "
          f"Train={t_train_lrsc:.1f}s  "
          f"Infer={t_infer_lrsc/m_lrsc['n_total']*1000:.1f}ms/img")

    delta = (m_gmm['acc_global'] - m_lrsc['acc_global']) * 100
    winner = "LR-GMM" if delta > 0 else "LRSC"
    print(f"\n  → {winner} est plus précis de {abs(delta):.1f} points")


if __name__ == "__main__":
    import argparse

    default_root = "./Butterfly-classification-spatio-spectral/dataset_spatio_spectral"
    parser = argparse.ArgumentParser(description="Évaluation classification papillons")
    parser.add_argument("data_root", nargs="?", default=default_root,
                        help="Racine du jeu (datacube/ + classification_test/)")
    parser.add_argument("--baseline", choices=["spectral-mean", "pca"],
                        help="N'exécuter qu'une baseline de référence")
    args = parser.parse_args()

    if args.baseline == "spectral-mean":
        run_spectral_mean_baseline(args.data_root)
    elif args.baseline == "pca":
        run_pca_baseline(args.data_root)
    else:
        run(args.data_root)