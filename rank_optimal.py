"""
rank_optimal.py — Optimisation du rang par séparabilité intrinsèque
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Objectif : trouver le rang optimal de réduction (VIS / NIR) à partir des
cubes de référence (datacube/), via Fisher et Bhattacharyya normalisée.

Le protocole d'images de test (160 = 80 VIS + 80 NIR) est défini dans
common_helpers.py (voir butterfly_splits.py) ; ce script n'utilise que les cubes.

Corrections v2 :
  - Bhattacharyya normalisée par rang (DB_norm = DB / r) pour éviter la
    croissance mécanique avec r. On mesure la séparabilité MOYENNE par
    composante, ce qui pénalise les dimensions peu informatives.
  - Détection du coude par dérivée seconde (méthode du "genou" robuste)
    plutôt que par seuil de gain marginal.
  - Figure supplémentaire : gain marginal Fisher et Bhattacharyya normalisée
    pour visualiser clairement le point de saturation.

Métriques :
  1. Critère de Fisher agrégé  — var_inter / var_intra dans le sous-espace.
  2. Bhattacharyya normalisée  — DB(r) / r : séparabilité moyenne par dimension.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations
import spectral
import warnings

warnings.filterwarnings("ignore")

from butterfly_splits import split_counts

# ─── Configuration ────────────────────────────────────────────────────────────
SPECIES_MAP   = {"AE": 0, "AO": 1, "DC": 2, "HM": 3}
N_BANDS       = 192
N_VIS_BANDS   = 64                    # bandes 0–63 (caméra XIMEA, cf. diagnostic)
VIS_BANDS     = list(range(0, N_VIS_BANDS))
NIR_BANDS     = list(range(N_VIS_BANDS, N_BANDS))
RANKS_TO_TEST = list(range(1, 21))

COLORS = {
    "vis": "#2d4a6e",
    "nir": "#7c3030",
    "vis_b": "#4a7c59",
    "nir_b": "#c47d2a",
}


# ─── Chargement ───────────────────────────────────────────────────────────────

def load_cube_data(cube_dir: Path) -> np.ndarray:
    hdr_path  = next(cube_dir.glob("*.hdr"))
    mask_path = next(cube_dir.glob("*_mask.npy"))
    cube = spectral.open_image(str(hdr_path)).load().astype(np.float32)
    mask = np.load(str(mask_path))
    return cube[mask.astype(bool)]


def load_all_species(data_root: Path) -> dict:
    cube_base = data_root / "datacube"
    data = {}
    for sp_name in SPECIES_MAP:
        print(f"  Chargement {sp_name}...")
        cubes = [load_cube_data(d) for d in (cube_base / sp_name).glob("cube *")]
        px  = np.vstack(cubes)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(px), size=min(10_000, len(px)), replace=False)
        data[sp_name] = px[idx]
    return data


# ─── Métriques ────────────────────────────────────────────────────────────────

def fisher_criterion(projections: dict, rank: int) -> float:
    """
    Critère de Fisher agrégé : moyenne sur les rank dimensions de
    (variance inter-classes) / (variance intra-classes).
    """
    all_proj    = np.vstack(list(projections.values()))
    global_mean = all_proj.mean(axis=0)

    fisher_dims = []
    for k in range(rank):
        var_inter = var_intra = 0.0
        for Y in projections.values():
            n_i   = len(Y)
            mu_i  = Y[:, k].mean()
            var_inter += n_i * (mu_i - global_mean[k]) ** 2
            var_intra += np.var(Y[:, k]) * n_i
        fisher_dims.append(var_inter / (var_intra + 1e-10))
    return float(np.mean(fisher_dims))


def bhattacharyya_pair(mu1, cov1, mu2, cov2) -> float:
    """Distance de Bhattacharyya entre deux gaussiennes multivariées."""
    cov_avg = (cov1 + cov2) / 2.0
    d = len(mu1)
    reg = 1e-6 * np.eye(d)
    diff = mu1 - mu2
    try:
        inv_avg  = np.linalg.inv(cov_avg + reg)
        term1    = 0.125 * diff @ inv_avg @ diff
    except np.linalg.LinAlgError:
        term1 = 0.0
    _, ld_avg = np.linalg.slogdet(cov_avg + reg)
    _, ld1    = np.linalg.slogdet(cov1 + reg)
    _, ld2    = np.linalg.slogdet(cov2 + reg)
    term2 = 0.5 * (ld_avg - 0.5 * (ld1 + ld2))
    return float(max(0.0, term1 + term2))


def bhattacharyya_normalized(projections: dict, rank: int) -> float:
    """
    Distance de Bhattacharyya NORMALISÉE par rang = DB(r) / r.

    Diviser par r élimine la croissance mécanique due à l'ajout de
    dimensions : on mesure la séparabilité MOYENNE par composante.
    Une valeur qui décroît après un certain rang indique que les nouvelles
    composantes n'apportent pas de séparabilité supplémentaire par unité
    de dimension — elles diluent le signal discriminant dans du bruit.
    """
    species = list(projections.keys())
    distances = []
    for sp1, sp2 in combinations(species, 2):
        Y1, Y2 = projections[sp1], projections[sp2]
        mu1, mu2 = Y1.mean(axis=0), Y2.mean(axis=0)
        if rank == 1:
            cov1 = np.array([[np.var(Y1) + 1e-6]])
            cov2 = np.array([[np.var(Y2) + 1e-6]])
        else:
            cov1 = np.cov(Y1.T) + 1e-6 * np.eye(rank)
            cov2 = np.cov(Y2.T) + 1e-6 * np.eye(rank)
        distances.append(bhattacharyya_pair(mu1, cov1, mu2, cov2))

    raw = float(np.mean(distances))
    return raw / rank          # ← normalisation par rang


# ─── Courbes de séparabilité ──────────────────────────────────────────────────

def compute_separability_curve(species_data: dict, bands: list,
                                ranks: list) -> dict:
    """Calcule Fisher et Bhattacharyya normalisée pour chaque rang."""
    domain_data = {sp: X[:, bands] for sp, X in species_data.items()}
    X_all  = np.vstack(list(domain_data.values()))
    mu_all = X_all.mean(axis=0)
    Xc_all = X_all - mu_all
    _, _, Vh_all = np.linalg.svd(Xc_all, full_matrices=False)

    fisher_scores = []
    bhatt_scores  = []

    for r in ranks:
        basis = Vh_all[:r, :]
        projections = {
            sp: (X_sp - mu_all) @ basis.T
            for sp, X_sp in domain_data.items()
        }
        f = fisher_criterion(projections, r)
        b = bhattacharyya_normalized(projections, r)
        fisher_scores.append(f)
        bhatt_scores.append(b)
        print(f"    Rang {r:2d} → Fisher={f:.4f}  Bhattacharyya_norm={b:.4f}")

    return {"fisher": fisher_scores, "bhattacharyya_norm": bhatt_scores}


# ─── Détection du coude par dérivée seconde ───────────────────────────────────

def find_optimal_rank_knee(scores: list, ranks: list) -> int:
    """
    Méthode du 'genou' (knee point) par dérivée seconde.
    Le coude est le rang où la courbure de la courbe est maximale,
    c'est-à-dire là où le gain marginal change le plus vite.

    Pour une courbe montante puis plate (Fisher) : coude = dernier
    rang avec gain encore significatif.
    Pour une courbe descendante (Fisher NIR) : coude = rang du pic.
    """
    s = np.array(scores, dtype=float)

    # Cas 1 : courbe avec un pic clair → retourner le rang du pic
    peak_idx = int(np.argmax(s))
    if peak_idx < len(s) - 1:
        # Vérifier que la chute après le pic est significative (>15%)
        drop = (s[peak_idx] - s[-1]) / (s[peak_idx] + 1e-10)
        if drop > 0.15:
            return ranks[peak_idx]

    # Cas 2 : courbe monotone → dérivée seconde (courbure)
    if len(s) < 3:
        return ranks[int(np.argmax(s))]
    d1 = np.gradient(s)
    d2 = np.gradient(d1)
    # Pour une courbe croissante qui sature, d2 est le plus négatif au coude
    knee_idx = int(np.argmin(d2))
    return ranks[knee_idx]


def find_optimal_rank_peak(scores: list, ranks: list) -> int:
    """Retourne simplement le rang du score maximal."""
    return ranks[int(np.argmax(scores))]


# ─── Visualisation ────────────────────────────────────────────────────────────

def plot_all(ranks, vis_scores, nir_scores, opt_vis, opt_nir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#f5f0e8")
    fig.suptitle(
        "Séparabilité intrinsèque par domaine spectral\n"
        "Critère de Fisher et Bhattacharyya normalisée (DB / rang)",
        fontweight="bold", fontsize=13
    )

    panels = [
        (axes[0, 0], vis_scores["fisher"],
         "Fisher — Domaine VIS", COLORS["vis"],
         opt_vis["fisher_peak"], opt_vis["fisher_knee"]),
        (axes[0, 1], nir_scores["fisher"],
         "Fisher — Domaine NIR", COLORS["nir"],
         opt_nir["fisher_peak"], opt_nir["fisher_knee"]),
        (axes[1, 0], vis_scores["bhattacharyya_norm"],
         "Bhattacharyya normalisée — VIS", COLORS["vis_b"],
         opt_vis["bhatt_peak"], opt_vis["bhatt_knee"]),
        (axes[1, 1], nir_scores["bhattacharyya_norm"],
         "Bhattacharyya normalisée — NIR", COLORS["nir_b"],
         opt_nir["bhatt_peak"], opt_nir["bhatt_knee"]),
    ]

    for ax, scores, title, color, peak, knee in panels:
        ax.set_facecolor("#faf7f0")
        ax.plot(ranks, scores, "o-", color=color, lw=2, markersize=5)
        ax.axvline(peak, color="#2d4a6e", lw=1.3, linestyle="--",
                   label=f"Pic = {peak}")
        if knee != peak:
            ax.axvline(knee, color="#7c3030", lw=1.3, linestyle=":",
                       label=f"Coude = {knee}")
        ax.scatter([peak], [scores[ranks.index(peak)]],
                   color=color, s=110, zorder=5)
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("Rang de réduction")
        ax.set_ylabel("Score")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("rank_separability_curves_v2.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("  [Plot] → rank_separability_curves_v2.png")


def plot_marginal_gains(ranks, vis_scores, nir_scores):
    """Gain marginal normalisé de Fisher pour visualiser la saturation."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#f5f0e8")

    for ax, scores, label, color in [
        (axes[0], vis_scores["fisher"], "VIS", COLORS["vis"]),
        (axes[1], nir_scores["fisher"], "NIR", COLORS["nir"]),
    ]:
        s = np.array(scores)
        gains = np.diff(s, prepend=0.0)
        gains_norm = gains / (np.abs(gains).max() + 1e-10)

        ax.set_facecolor("#faf7f0")
        ax.bar(ranks, gains_norm, color=color, alpha=0.7, width=0.7)
        ax.axhline(0, color="gray", lw=0.8)
        ax.axhline(0.05, color="gray", lw=0.8, linestyle="--",
                   label="Seuil 5 %")
        ax.set_title(f"Gain marginal Fisher — {label}", fontweight="bold")
        ax.set_xlabel("Rang")
        ax.set_ylabel("Gain normalisé")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig("rank_marginal_gains.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("  [Plot] → rank_marginal_gains.png")


def plot_projection_2d(species_data: dict, bands: list,
                       rank: int, domain: str):
    sp_colors = {"AE": "#c47d2a", "AO": "#4a7c59",
                 "DC": "#2d4a6e", "HM": "#7c3030"}
    domain_data = {sp: X[:, bands] for sp, X in species_data.items()}
    X_all  = np.vstack(list(domain_data.values()))
    mu_all = X_all.mean(axis=0)
    _, _, Vh = np.linalg.svd(X_all - mu_all, full_matrices=False)
    basis = Vh[:rank, :]

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#f5f0e8")
    ax.set_facecolor("#faf7f0")

    for sp, X_sp in domain_data.items():
        proj = (X_sp - mu_all) @ basis.T
        rng  = np.random.default_rng(0)
        idx  = rng.choice(len(proj), size=min(600, len(proj)), replace=False)
        ax.scatter(proj[idx, 0],
                   proj[idx, 1] if rank > 1 else np.zeros(len(idx)),
                   color=sp_colors[sp], alpha=0.3, s=8, label=sp)
        mu_p = proj[:, :2].mean(axis=0)
        ax.scatter(mu_p[0], mu_p[1] if rank > 1 else 0,
                   color=sp_colors[sp], s=140, marker="*",
                   zorder=5, edgecolors="white", linewidths=0.6)

    ax.set_xlabel("Composante 1")
    ax.set_ylabel("Composante 2" if rank > 1 else "")
    ax.set_title(f"Projection 2D — Domaine {domain} (rang={rank})",
                 fontweight="bold")
    ax.legend(fontsize=10, markerscale=3)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fname = f"projection_2d_{domain.lower()}_v2.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  [Plot] → {fname}")


# ─── Point d'entrée ──────────────────────────────────────────────────────────

def run(data_root: str):
    data_root = Path(data_root)

    print("=" * 60)
    print("  OPTIMISATION DU RANG — SÉPARABILITÉ INTRINSÈQUE v2")
    print("=" * 60)
    sc = split_counts()
    print(f"  (Classification test : {sc['total']} images — common_helpers.py)")

    print("\n[1/4] Chargement des cubes hyperspectraux...")
    species_data = load_all_species(data_root)
    for sp, X in species_data.items():
        print(f"  {sp} : {X.shape[0]} pixels × {X.shape[1]} bandes")

    print(f"\n[2/4] Domaine VIS (bandes 0–{N_VIS_BANDS - 1})...")
    vis_scores = compute_separability_curve(species_data, VIS_BANDS, RANKS_TO_TEST)

    print(f"\n[3/4] Domaine NIR (bandes {N_VIS_BANDS}–{N_BANDS - 1})...")
    nir_scores = compute_separability_curve(species_data, NIR_BANDS, RANKS_TO_TEST)

    # Rangs optimaux — deux méthodes
    opt_vis = {
        "fisher_peak":  find_optimal_rank_peak(vis_scores["fisher"], RANKS_TO_TEST),
        "fisher_knee":  find_optimal_rank_knee(vis_scores["fisher"], RANKS_TO_TEST),
        "bhatt_peak":   find_optimal_rank_peak(vis_scores["bhattacharyya_norm"], RANKS_TO_TEST),
        "bhatt_knee":   find_optimal_rank_knee(vis_scores["bhattacharyya_norm"], RANKS_TO_TEST),
    }
    opt_nir = {
        "fisher_peak":  find_optimal_rank_peak(nir_scores["fisher"], RANKS_TO_TEST),
        "fisher_knee":  find_optimal_rank_knee(nir_scores["fisher"], RANKS_TO_TEST),
        "bhatt_peak":   find_optimal_rank_peak(nir_scores["bhattacharyya_norm"], RANKS_TO_TEST),
        "bhatt_knee":   find_optimal_rank_knee(nir_scores["bhattacharyya_norm"], RANKS_TO_TEST),
    }

    # Recommandation finale : consensus Fisher pic + Bhattacharyya normalisée pic
    rec_vis = opt_vis["fisher_peak"]
    rec_nir = opt_nir["fisher_peak"]

    print("\n[4/4] Génération des figures...")
    plot_all(RANKS_TO_TEST, vis_scores, nir_scores, opt_vis, opt_nir)
    plot_marginal_gains(RANKS_TO_TEST, vis_scores, nir_scores)
    plot_projection_2d(species_data, VIS_BANDS, rec_vis, "VIS")
    plot_projection_2d(species_data, NIR_BANDS, rec_nir, "NIR")

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  RÉSUMÉ — RANGS OPTIMAUX")
    print("─" * 60)

    for domain, scores, opt in [("VIS", vis_scores, opt_vis),
                                  ("NIR", nir_scores, opt_nir)]:
        f_scores = scores["fisher"]
        b_scores = scores["bhattacharyya_norm"]
        print(f"\n  Domaine {domain} :")
        print(f"    Fisher — pic au rang          : {opt['fisher_peak']}"
              f"  (score={f_scores[opt['fisher_peak']-1]:.4f})")
        print(f"    Fisher — coude au rang        : {opt['fisher_knee']}")
        print(f"    Bhattacharyya norm — pic       : {opt['bhatt_peak']}"
              f"  (score={b_scores[opt['bhatt_peak']-1]:.4f})")
        print(f"    Bhattacharyya norm — coude     : {opt['bhatt_knee']}")

    print(f"\n  ══ RECOMMANDATION FINALE ══")
    print(f"    Rang optimal VIS : {rec_vis}  (pic Fisher)")
    print(f"    Rang optimal NIR : {rec_nir}  (pic Fisher)")

    print("\n  Interprétation :")
    if rec_vis > rec_nir:
        print(f"  • Rang VIS ({rec_vis}) > Rang NIR ({rec_nir}) :")
        print("    Le signal VIS est plus riche en composantes discriminantes.")
        print("    Le signal NIR se concentre sur très peu de dimensions utiles.")
    elif rec_vis == rec_nir:
        print("  • Rang VIS = Rang NIR : les deux domaines ont une richesse")
        print("    discriminante similaire.")
    else:
        print(f"  • Rang NIR ({rec_nir}) > Rang VIS ({rec_vis}) : inattendu,")
        print("    vérifier la qualité du signal NIR.")

    if opt_vis["fisher_peak"] == opt_vis["bhatt_peak"]:
        print("  • Fisher et Bhattacharyya convergent pour VIS → résultat robuste.")
    else:
        print("  • Fisher et Bhattacharyya divergent pour VIS → distributions")
        print("    non gaussiennes probables, privilégier Fisher.")

    if opt_nir["fisher_peak"] == opt_nir["bhatt_peak"]:
        print("  • Fisher et Bhattacharyya convergent pour NIR → résultat robuste.")
    else:
        print("  • Fisher et Bhattacharyya divergent pour NIR → distributions")
        print("    non gaussiennes probables, privilégier Fisher.")

    return {"opt_vis": rec_vis, "opt_nir": rec_nir,
            "vis_scores": vis_scores, "nir_scores": nir_scores}


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else \
        "./Butterfly-classification-spatio-spectral/dataset_spatio_spectral"
    run(root)