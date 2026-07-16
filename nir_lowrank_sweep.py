"""
Balayage de variantes NIR **strictement rang faible** pour LR-GMM.
"""

import sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm
from sklearn.mixture import GaussianMixture
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, str(Path(__file__).parent))
from butterfly_splits import image_domain
from evaluation import (
    load_cube_data, decode_bmp, rpca_fast, SPECTRALON_COLS,
    N_SP_LINES, N_VIS_BANDS, VIS_BANDS, NIR_BANDS, SPECIES_LIST,
    COMPONENTS_PER_SP, collect_predictions, detailed_metrics,
    N_BANDS,
)

ROOT = Path(__file__).parent.parent / "Butterfly-classification-spatio-spectral"
TEST = ROOT / "dataset_spatio_spectral" / "classification_test"
CUBE = ROOT / "dataset_spatio_spectral" / "datacube"


class LRGMMNIRConfig:
    """LR-GMM configurable — reste rang faible par construction."""

    def __init__(
        self,
        vis_rank=4,
        nir_rank=4,
        rpca_vis=10,
        rpca_nir=12,
        nir_components=None,       # None → COMPONENTS_PER_SP
        nir_band_select=None,      # top-K bandes NIR discriminantes avant SVD
        projection="svd",          # svd | lda | fisher_svd
        shared_nir_basis=False,    # une base NIR commune à toutes les espèces
        nir_weights_only=False,    # pondération Fisher calculée sur NIR seul
        min_cols=5,
        decode_sigma_nir=2.0,      # lissage spatial decode_bmp pour bandes NIR
    ):
        self.vis_rank = vis_rank
        self.nir_rank = nir_rank
        self.rpca_vis = rpca_vis
        self.rpca_nir = rpca_nir
        self.nir_components = nir_components
        self.nir_band_select = nir_band_select
        self.projection = projection
        self.shared_nir_basis = shared_nir_basis
        self.nir_weights_only = nir_weights_only
        self.min_cols = min_cols
        self.decode_sigma_nir = decode_sigma_nir
        self.models_vis = {}
        self.models_nir = {}
        self.band_weights = None
        self.nir_active_bands = list(NIR_BANDS)
        self.nir_U_shared = None
        self.nir_mu_shared = None

    def _decode(self, bmp_path, sp_cols):
        if self.decode_sigma_nir == 2.0:
            from evaluation import decode_bmp as db
            return db(bmp_path, sp_cols)
        from PIL import Image
        raw = np.asarray(Image.open(bmp_path), dtype=np.float64)
        cleaned = np.delete(raw, np.s_[324:444], axis=0)[4:-4, :]
        sb, se = sp_cols
        refl = np.zeros((N_BANDS, cleaned.shape[1]))
        for b in range(N_BANDS):
            rows = cleaned[b * N_SP_LINES:(b + 1) * N_SP_LINES, :]
            white_ref = np.mean(np.sort(rows[:, sb:se].flatten())[-50:])
            refl[b, :] = rows.mean(axis=0) / (white_ref if white_ref > 0 else 1.0)
        refl = np.clip(refl, 0.0, 1.5)
        for b in range(N_BANDS):
            sig = self.decode_sigma_nir if b >= N_VIS_BANDS else 2.0
            refl[b, :] = gaussian_filter1d(refl[b, :], sigma=sig)
        return refl

    def _select_nir_bands(self, X_list):
        if not self.nir_band_select:
            return list(NIR_BANDS)
        means = np.array([np.mean(X[:, NIR_BANDS], axis=0) for X in X_list])
        scores = np.var(means, axis=0)
        idx = np.argsort(scores)[-self.nir_band_select:]
        return [NIR_BANDS[i] for i in np.sort(idx)]

    def _project_basis(self, X_d, labels=None, rank=4):
        mu = X_d.mean(0)
        Xc = X_d - mu
        if self.projection == "lda" and labels is not None:
            lda = LinearDiscriminantAnalysis(n_components=min(rank, 3))
            lda.fit(Xc, labels)
            U = lda.scalings_[:, :rank] if lda.scalings_.shape[1] >= rank else lda.scalings_
            if U.shape[1] < rank:
                _, _, Vh = np.linalg.svd(Xc, full_matrices=False)
                pad = Vh[: rank - U.shape[1], :].T
                U = np.hstack([U, pad])
            return mu, U[:, :rank]
        if self.projection == "fisher_svd":
            # SVD sur matrice pondérée par variance inter-espèces par bande
            return mu, self._svd_basis(Xc, rank)
        _, _, Vh = np.linalg.svd(Xc, full_matrices=False)
        return mu, Vh[:rank, :].T

    def _svd_basis(self, Xc, rank):
        _, _, Vh = np.linalg.svd(Xc, full_matrices=False)
        return Vh[:rank, :].T

    def _fit_domain(self, X_list, bands, rank, rpca_r, store, n_comp_map, use_lda=False):
        if bands[0] in NIR_BANDS and self.shared_nir_basis:
            # base commune NIR
            X_all = np.vstack([X[::max(1, len(X) // 8000), bands] for X in X_list])
            L = rpca_fast(X_all, rpca_r)
            self.nir_mu_shared, self.nir_U_shared = self._project_basis(L, None, rank)
            for i, sp in enumerate(SPECIES_LIST):
                sub = X_list[i][::max(1, len(X_list[i]) // 5000)]
                X_d = sub[:, bands]
                Lsp = rpca_fast(X_d, rpca_r)
                Y = (Lsp - self.nir_mu_shared) @ self.nir_U_shared
                nc = n_comp_map.get(sp, COMPONENTS_PER_SP[sp])
                gmm = GaussianMixture(n_components=nc, covariance_type="full",
                                      random_state=42, reg_covar=1e-3)
                gmm.fit(Y)
                store[sp] = self._pack_components(
                    self.nir_mu_shared, self.nir_U_shared, gmm, len(bands))
            return

        if use_lda and bands[0] in NIR_BANDS:
            chunks, labels = [], []
            for i, sp in enumerate(SPECIES_LIST):
                sub = X_list[i][::max(1, len(X_list[i]) // 8000)]
                chunks.append(sub[:, bands])
                labels.append(np.full(len(sub), i))
            L_all = rpca_fast(np.vstack(chunks), rpca_r)
            y_all = np.concatenate(labels)
            mu, U_r = self._project_basis(L_all, y_all, rank)
            for i, sp in enumerate(SPECIES_LIST):
                sub = X_list[i][::max(1, len(X_list[i]) // 5000)]
                L = rpca_fast(sub[:, bands], rpca_r)
                Y = (L - mu) @ U_r
                nc = n_comp_map.get(sp, COMPONENTS_PER_SP[sp])
                gmm = GaussianMixture(n_components=nc, covariance_type="full",
                                      random_state=42, reg_covar=1e-3)
                gmm.fit(Y)
                store[sp] = self._pack_components(mu, U_r, gmm, len(bands))
            return

        for i, sp in enumerate(SPECIES_LIST):
            sub = X_list[i][::max(1, len(X_list[i]) // 5000)]
            X_d = sub[:, bands]
            L = rpca_fast(X_d, rpca_r)
            labels = np.full(len(L), i)
            mu, U_r = self._project_basis(L, labels if False else None, rank)
            Y = (L - mu) @ U_r
            nc = n_comp_map.get(sp, COMPONENTS_PER_SP[sp])
            gmm = GaussianMixture(n_components=nc, covariance_type="full",
                                  random_state=42, reg_covar=1e-3)
            gmm.fit(Y)
            store[sp] = self._pack_components(mu, U_r, gmm, len(bands))

    def _pack_components(self, mu, U_r, gmm, n_bands):
        out = []
        for k in range(gmm.n_components):
            out.append({
                "mean": mu + U_r @ gmm.means_[k],
                "var": np.diag(U_r @ gmm.covariances_[k] @ U_r.T) + 1e-3,
                "alpha": gmm.weights_[k],
            })
        return out

    def fit(self, X_list):
        self.nir_active_bands = self._select_nir_bands(X_list)
        if self.nir_weights_only:
            means = np.array([np.mean(X[:, self.nir_active_bands], axis=0) for X in X_list])
            vb_nir = np.var(means, axis=0)
            w = np.zeros(N_BANDS)
            for j, b in enumerate(self.nir_active_bands):
                w[b] = vb_nir[j]
            w[VIS_BANDS] = np.var(
                np.array([np.mean(X[:, VIS_BANDS], axis=0) for X in X_list]), axis=0
            ).sum() / len(VIS_BANDS)  # VIS poids moyen pour ne pas nul
            self.band_weights = w / (w.sum() + 1e-9)
        else:
            all_means = [np.mean(X, axis=0) for X in X_list]
            vb = np.var(all_means, axis=0)
            self.band_weights = vb / (vb.sum() + 1e-9)

        n_comp_nir = self.nir_components or COMPONENTS_PER_SP
        if isinstance(n_comp_nir, int):
            n_comp_nir = {sp: n_comp_nir for sp in SPECIES_LIST}

        self._fit_domain(X_list, VIS_BANDS, self.vis_rank, self.rpca_vis,
                         self.models_vis, COMPONENTS_PER_SP, use_lda=False)
        self._fit_domain(X_list, self.nir_active_bands, self.nir_rank, self.rpca_nir,
                         self.models_nir, n_comp_nir,
                         use_lda=(self.projection == "lda"))

    def predict(self, refl, mask, bmp_name, folder):
        domain = image_domain(folder, bmp_name)
        if domain == "VIS":
            bands, models, offset = VIS_BANDS, self.models_vis, 0
        elif domain == "NIR":
            bands, models, offset = self.nir_active_bands, self.models_nir, N_VIS_BANDS
        else:
            return "Unknown"
        ll = {sp: 0.0 for sp in SPECIES_LIST}
        band_to_local = {b: i for i, b in enumerate(bands)} if domain == "NIR" else {}
        for b in bands:
            m = mask[b * N_SP_LINES:(b + 1) * N_SP_LINES, :].any(axis=0)
            if m.sum() < self.min_cols:
                continue
            pix = refl[b, m]
            w = self.band_weights[b]
            bi = band_to_local.get(b, b - offset) if domain == "NIR" else b - offset
            for sp in SPECIES_LIST:
                lik = np.zeros_like(pix, dtype=float)
                for c in models[sp]:
                    v = c["var"][bi]
                    lik += c["alpha"] * norm.pdf(pix, c["mean"][bi], np.sqrt(v))
                ll[sp] += np.sum(w * np.log(lik + 1e-50))
        return max(ll, key=ll.get)


def eval_cfg(cfg, name, X_list):
    cfg.fit(X_list)
    results = []
    from butterfly_splits import FOLDER_TO_SP
    decode_fn = getattr(cfg, "_decode", None)
    for folder, true_sp in FOLDER_TO_SP.items():
        fp = TEST / folder
        for bmp in sorted(fp.glob("*.bmp")):
            mask_path = fp / (bmp.name + "_mask.npy")
            if not mask_path.exists():
                continue
            if image_domain(folder, bmp.name) is None:
                continue
            try:
                if decode_fn:
                    refl = decode_fn(str(bmp), SPECTRALON_COLS[true_sp])
                else:
                    from evaluation import decode_bmp
                    refl = decode_bmp(str(bmp), SPECTRALON_COLS[true_sp])
                mask = np.load(str(mask_path))
                pred = cfg.predict(refl, mask, bmp.name, folder)
                if pred == "Unknown":
                    continue
                results.append({"true": true_sp, "pred": pred,
                                "domain": image_domain(folder, bmp.name), "folder": folder})
            except Exception:
                pass
    m = detailed_metrics(results, name)
    print(f"  {name:42s}  G={m['acc_global']*100:5.1f}%  "
          f"VIS={m['acc_vis']*100:5.1f}%  NIR={m['acc_nir']*100:5.1f}%")
    return m


def main():
    print("Chargement cubes...")
    X_list = [
        np.vstack([load_cube_data(d) for d in sorted((CUBE / sp).glob("cube *"))])
        for sp in SPECIES_LIST
    ]

    print("\n=== BASELINE ===")
    eval_cfg(LRGMMNIRConfig(nir_rank=2), "baseline r_nir=2", X_list)
    eval_cfg(LRGMMNIRConfig(nir_rank=4), "r_nir=4", X_list)

    print("\n=== RANG & RPCA NIR ===")
    for r, rpca in [(3, 10), (4, 12), (4, 16), (5, 12), (6, 14), (8, 16)]:
        eval_cfg(LRGMMNIRConfig(nir_rank=r, rpca_nir=rpca),
                 f"r={r} rpca={rpca}", X_list)

    print("\n=== COMPOSANTES GMM NIR (sous-espace rang faible) ===")
    for k in [6, 8, 10, 14]:
        eval_cfg(LRGMMNIRConfig(nir_rank=4, nir_components=k),
                 f"r=4 + {k} comp. GMM", X_list)

    print("\n=== PROJECTION SUPERVISÉE (LDA, rang faible) ===")
    eval_cfg(LRGMMNIRConfig(nir_rank=4, projection="lda"),
             "LDA r=4", X_list)
    eval_cfg(LRGMMNIRConfig(nir_rank=3, projection="lda"),
             "LDA r=3", X_list)

    print("\n=== SÉLECTION BANDES NIR + SVD (toujours rang faible) ===")
    for k in [32, 48, 64, 80]:
        eval_cfg(LRGMMNIRConfig(nir_rank=4, nir_band_select=k),
                 f"top-{k} bandes NIR + r=4", X_list)

    print("\n=== BASE NIR PARTAGÉE ===")
    eval_cfg(LRGMMNIRConfig(nir_rank=4, shared_nir_basis=True),
             "base NIR commune r=4", X_list)

    print("\n=== PONDÉRATION & PRÉTRAITEMENT NIR ===")
    eval_cfg(LRGMMNIRConfig(nir_rank=4, nir_weights_only=True),
             "poids NIR-only", X_list)
    eval_cfg(LRGMMNIRConfig(nir_rank=4, decode_sigma_nir=0.0),
             "sans lissage NIR", X_list)
    eval_cfg(LRGMMNIRConfig(nir_rank=4, decode_sigma_nir=1.0),
             "lissage NIR sigma=1", X_list)
    eval_cfg(LRGMMNIRConfig(nir_rank=4, min_cols=3),
             "seuil 3 colonnes/bande", X_list)

    print("\n=== COMBINAISONS PROMETTEUSES ===")
    eval_cfg(LRGMMNIRConfig(nir_rank=4, nir_components=14, rpca_nir=16,
                            nir_band_select=64, nir_weights_only=True),
             "combo: r=4,14GMM,64bandes", X_list)
    eval_cfg(LRGMMNIRConfig(nir_rank=4, nir_components=14, projection="lda",
                            nir_band_select=48),
             "combo: LDA,r=4,14GMM,48bandes", X_list)


if __name__ == "__main__":
    main()
