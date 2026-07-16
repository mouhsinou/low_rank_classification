"""
Diagnostic NIR vs VIS — push-broom / qualité spectrale.

Répartition des images : butterfly_splits.py (common_helpers.py).
→ 80 images VIS + 80 images NIR = 160 au total.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import warnings

from butterfly_splits import DOMAIN_BY_FOLDER, FOLDER_TO_SP, image_domain, split_counts

# ─── Config ───────────────────────────────────────────────────────────────────
N_BANDS          = 192
N_VIS_BANDS      = 64      # bandes 0–63  (470–700 nm, capteur IMEC CMV2K-LS150)
N_SP_LINES       = 5
BMP_OFFSET_DEL   = (324, 444)  # lignes à supprimer (artefact push-broom)
BMP_TRIM         = 4           # lignes à rogner en haut et bas après suppression
MIN_PIX          = 20

SPECTRALON_COLS = {
    "HM": (250, 800), "DC": (250, 800),
    "AO": (200, 500), "AE": (100, 450)
}

COLORS = {"AE": "#c47d2a", "AO": "#4a7c59", "DC": "#2d4a6e", "HM": "#7c3030"}

BAND_SLICES = {
    "VIS": slice(0, N_VIS_BANDS),
    "NIR": slice(N_VIS_BANDS, N_BANDS),
}


def load_bmp_reflectance(bmp_path: str, sp_cols: tuple) -> tuple:
    """
    Décodage BMP aligné sur evaluation.py / decode_bmp :
      - Suppression des lignes d'artefact push-broom (324:444)
      - Rognage 4 lignes haut/bas
      - White ref = mean des 50 pixels les plus brillants du spectralon
      - Lissage gaussien spatial (sigma=2) comme dans evaluate.py

    Returns
    -------
    refl   : (N_BANDS, width) float32 — réflectance normalisée
    sp_raw : (N_BANDS, N_SP_LINES * n_sp_cols) float64 — spectralon brut
             pour estimation du SNR instrumental
    """
    from scipy.ndimage import gaussian_filter1d
    raw     = np.asarray(Image.open(bmp_path), dtype=np.float64)
    # Même pré-traitement que decode_bmp dans evaluation.py
    cleaned = np.delete(raw, np.s_[BMP_OFFSET_DEL[0]:BMP_OFFSET_DEL[1]], axis=0)
    cleaned = cleaned[BMP_TRIM:-BMP_TRIM, :]
    sb, se  = sp_cols
    n_sp    = se - sb
    refl    = np.zeros((N_BANDS, cleaned.shape[1]), dtype=np.float32)
    sp_raw  = np.zeros((N_BANDS, N_SP_LINES * n_sp), dtype=np.float64)

    for b in range(N_BANDS):
        rows = cleaned[b * N_SP_LINES:(b + 1) * N_SP_LINES, :]

        sp_zone   = rows[:, sb:se]
        sp_flat   = sp_zone.flatten()
        sp_raw[b] = sp_flat

        # White ref : moyenne des 50 pixels les plus brillants (= evaluation.py)
        white_ref = np.mean(np.sort(sp_flat)[-50:])

        refl[b, :] = rows.mean(axis=0) / (white_ref if white_ref > 0 else 1.0)

    refl = np.clip(refl, 0.0, 1.5).astype(np.float32)

    # Lissage gaussien spatial (sigma=2) — identique à evaluation.py
    for b in range(N_BANDS):
        refl[b, :] = gaussian_filter1d(refl[b, :], sigma=2.0)

    return refl, sp_raw


def extract_masked_spectra(refl: np.ndarray, mask: np.ndarray) -> dict:
    spectra = {}
    for b in range(N_BANDS):
        r0 = b * N_SP_LINES
        r1 = r0 + N_SP_LINES
        sub_mask = mask[r0:r1, :].any(axis=0)
        if sub_mask.sum() < MIN_PIX:
            continue
        spectra[b] = refl[b, sub_mask]
    return spectra


def compute_snr(sp_raw: np.ndarray) -> np.ndarray:
    """
    SNR instrumental estimé sur la zone spectralon (référence blanche).

    La référence spectralon est spatialement uniforme par définition :
    sa std spatiale mesure donc le bruit pur du capteur (bruit de photons +
    bruit de lecture + bruit thermique).

        SNR(b) = mean(spectralon_b) / std(spectralon_b)

    C'est la définition standard en imagerie hyperspectrale push-broom
    (cf. Iordache et al., 2014 ; Rasti et al., 2018).
    """
    snr = np.zeros(N_BANDS)
    for b in range(N_BANDS):
        vals  = sp_raw[b]
        s_mu  = vals.mean()
        s_sig = vals.std()
        if s_mu < 1.0 or s_sig < 1e-8:
            snr[b] = 0.0
        else:
            snr[b] = min(s_mu / s_sig, 1e4)
    return snr


def run_diagnostic(data_root: str):
    data_root = Path(data_root)
    test_dir  = data_root / "classification_test"
    sc        = split_counts()

    print("=" * 60)
    print("  DIAGNOSTIC NIR vs VIS")
    print("=" * 60)
    print(f"  Protocole : {sc['total']} images ({sc['vis']} VIS + {sc['nir']} NIR)")

    mean_spectra  = {"VIS": {}, "NIR": {}}
    snr_by_type   = {"VIS": [], "NIR": []}
    n_processed   = {"VIS": 0, "NIR": 0}

    for folder, sp in FOLDER_TO_SP.items():
        folder_path = test_dir / folder
        if not folder_path.exists():
            continue

        sp_cols = SPECTRALON_COLS[sp]
        sp_means_vis, sp_means_nir = [], []

        for bmp_name, zone in sorted(DOMAIN_BY_FOLDER[folder].items()):
            bmp_file  = folder_path / bmp_name
            mask_path = folder_path / (bmp_name + "_mask.npy")
            if not bmp_file.exists() or not mask_path.exists():
                warnings.warn(f"Manquant : {folder}/{bmp_name}")
                continue

            try:
                refl, sp_raw = load_bmp_reflectance(str(bmp_file), sp_cols)
                mask = np.load(str(mask_path))
                spectra = extract_masked_spectra(refl, mask)
                if not spectra:
                    continue

                mean_sp = np.array([
                    spectra[b].mean() if b in spectra else 0.0
                    for b in range(N_BANDS)
                ])
                # SNR instrumental estimé via le spectralon (référence blanche)
                snr = compute_snr(sp_raw)

                if zone == "VIS":
                    sp_means_vis.append(mean_sp)
                    snr_by_type["VIS"].append(snr)
                    n_processed["VIS"] += 1
                else:
                    sp_means_nir.append(mean_sp)
                    snr_by_type["NIR"].append(snr)
                    n_processed["NIR"] += 1

            except Exception as e:
                warnings.warn(f"{bmp_name}: {e}")

        if sp_means_vis:
            mean_spectra["VIS"][sp] = np.mean(sp_means_vis, axis=0)
        if sp_means_nir:
            mean_spectra["NIR"][sp] = np.mean(sp_means_nir, axis=0)

    n_vis, n_nir = n_processed["VIS"], n_processed["NIR"]
    print(f"\n  Images traitées : VIS={n_vis}  NIR={n_nir}")
    if n_vis != n_nir:
        print("  ⚠ Effectifs différents — vérifier masques / fichiers manquants")
    elif n_vis == sc["vis"] == sc["nir"]:
        print(f"  ✓ {sc['total']} images (common_helpers.py)")

    # ── Plot 1 : Spectres moyens VIS vs NIR ──────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#f5f0e8")

    for ax, zone in zip(axes, ["VIS", "NIR"]):
        ax.set_facecolor("#faf7f0")
        ax.set_title(f"Spectres moyens — {zone}", fontweight="bold", fontsize=12)
        for sp, spec in mean_spectra[zone].items():
            ax.plot(spec, color=COLORS[sp], lw=2.0, label=f"{sp}", alpha=0.85)
        ax.set_xlabel("Indice de bande (0–191)")
        ax.set_ylabel("Réflectance estimée")
        ax.legend(fontsize=9)
        ax.axvline(N_VIS_BANDS, color="gray", lw=0.8, linestyle="--",
                   label=f"Limite VIS/NIR (bande {N_VIS_BANDS})")

    plt.tight_layout()
    fig.suptitle("Comparaison spectres VIS vs NIR  —  Espèces de papillons",
                 fontweight="bold", y=1.02)
    plt.savefig("diag_spectra_vis_nir.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("  [Plot] → diag_spectra_vis_nir.png")

    # ── Plot 2 : Variance inter-espèces (bandes du domaine) ───────────────────
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 4))
    fig2.patch.set_facecolor("#f5f0e8")

    for ax, zone in zip(axes2, ["VIS", "NIR"]):
        ax.set_facecolor("#faf7f0")
        specs = mean_spectra[zone]
        if len(specs) < 2:
            ax.set_title(f"{zone} — pas assez de données")
            continue

        b_sl = BAND_SLICES[zone]
        matrix    = np.stack([s[b_sl] for s in specs.values()])
        band_idx  = np.arange(b_sl.start, b_sl.stop)
        var_inter = np.var(matrix, axis=0)
        ax.fill_between(band_idx, var_inter, color=COLORS["DC"], alpha=0.5)
        ax.plot(band_idx, var_inter, color=COLORS["HM"], lw=1.5)
        ax.set_title(
            f"Variance inter-espèces — images {zone} "
            f"(bandes {b_sl.start}–{b_sl.stop - 1}, n={n_processed[zone]})",
            fontweight="bold",
        )
        ax.set_xlabel("Indice de bande")
        ax.set_ylabel("Variance")

        top10_global = (np.argsort(var_inter)[-10:] + b_sl.start).tolist()
        print(f"\n  {zone} (n={n_processed[zone]} img) — "
              f"Top 10 bandes : {sorted(top10_global)}")

    plt.tight_layout()
    plt.savefig("diag_variance_bands.png", dpi=150,
                bbox_inches="tight", facecolor=fig2.get_facecolor())
    print("  [Plot] → diag_variance_bands.png")

    # ── Plot 3 : SNR moyen par bande ─────────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    fig3.patch.set_facecolor("#f5f0e8")
    ax3.set_facecolor("#faf7f0")

    for zone, color in [("VIS", COLORS["DC"]), ("NIR", COLORS["HM"])]:
        if snr_by_type[zone]:
            snr_mean = np.mean(snr_by_type[zone], axis=0)
            snr_std  = np.std(snr_by_type[zone], axis=0)
            ax3.plot(snr_mean, color=color, lw=2.0, label=f"SNR moyen ({zone})")
            ax3.fill_between(range(N_BANDS),
                             snr_mean - snr_std, snr_mean + snr_std,
                             alpha=0.15, color=color)

    ax3.axvline(N_VIS_BANDS, color="gray", lw=0.8, linestyle="--",
                label=f"Limite VIS/NIR (bande {N_VIS_BANDS})")
    ax3.set_xlabel("Indice de bande")
    ax3.set_ylabel("SNR")
    ax3.set_title("SNR moyen par bande — Images VIS vs NIR", fontweight="bold")
    ax3.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("diag_snr.png", dpi=150,
                bbox_inches="tight", facecolor=fig3.get_facecolor())
    print("  [Plot] → diag_snr.png")

    # ── Résumé numérique ─────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  RÉSUMÉ NUMÉRIQUE")
    print("─" * 60)

    for zone in ["VIS", "NIR"]:
        specs = mean_spectra[zone]
        if len(specs) < 2:
            print(f"  {zone}: données insuffisantes")
            continue
        b_sl = BAND_SLICES[zone]
        matrix    = np.stack([s[b_sl] for s in specs.values()])
        var_inter = np.var(matrix, axis=0)
        print(f"\n  {zone} (n={n_processed[zone]} images, bandes {b_sl.start}–{b_sl.stop - 1}):")
        print(f"    Variance inter-espèces moyenne  : {var_inter.mean():.6f}")
        print(f"    Variance inter-espèces max      : {var_inter.max():.6f}")
        print(f"    Bandes à var > 50% du max       : "
              f"{(var_inter > 0.5*var_inter.max()).sum()}")
        if snr_by_type[zone]:
            snr_mean = np.mean(snr_by_type[zone], axis=0)
            snr_domain = snr_mean[b_sl]   # uniquement les bandes du domaine
            print(f"    SNR moyen bandes {zone} "
                  f"({b_sl.start}–{b_sl.stop - 1}) : {snr_domain.mean():.2f}")

    print("\n  Interprétation :")
    print("  • Si var_inter(NIR) << var_inter(VIS) → signal NIR non discriminant")
    print("  • Si SNR(NIR) << SNR(VIS)             → bruit instrumental NIR")


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else \
        "./Butterfly-classification-spatio-spectral/dataset_spatio_spectral"
    run_diagnostic(root)
