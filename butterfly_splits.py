"""
Répartition VIS / NIR pour classification_test.

Source de vérité : Butterfly-classification-spatio-spectral/common_helpers.py
(préfixes vis_ / nir_ sur images_sp1, images_sp4, images_sp7, images_sp10).

→ 20 VIS + 20 NIR par espèce, 80 + 80 = 160 images au total.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COMMON_HELPERS = (
    _REPO_ROOT / "Butterfly-classification-spatio-spectral" / "common_helpers.py"
)

_VAR_TO_FOLDER = {
    "images_sp1": "species1",
    "images_sp4": "species4",
    "images_sp7": "species7",
    "images_sp10": "species10",
}

FOLDER_TO_SP: Dict[str, str] = {
    "species1": "HM",
    "species4": "DC",
    "species7": "AO",
    "species10": "AE",
}
SP_TO_FOLDER: Dict[str, str] = {v: k for k, v in FOLDER_TO_SP.items()}


def load_domain_by_folder(common_helpers_path: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    """Parse common_helpers.py → {species_folder: {bmp_name: 'VIS'|'NIR'}}."""
    path = Path(common_helpers_path or DEFAULT_COMMON_HELPERS)
    if not path.is_file():
        raise FileNotFoundError(f"common_helpers introuvable : {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    out: Dict[str, Dict[str, str]] = {}

    for line in lines:
        for var, folder in _VAR_TO_FOLDER.items():
            if not line.startswith(f"{var} "):
                continue
            content = line.split("=", 1)[1]
            domain_map: Dict[str, str] = {}
            for name in re.findall(r"vis_(\d+\.bmp)", content):
                domain_map[name] = "VIS"
            for name in re.findall(r"nir_(\d+\.bmp)", content):
                if name in domain_map:
                    raise ValueError(
                        f"{path.name} : {name} est à la fois vis_ et nir_ pour {folder}"
                    )
                domain_map[name] = "NIR"
            out[folder] = domain_map
            break

    expected = set(_VAR_TO_FOLDER.values())
    if set(out) != expected:
        missing = expected - set(out)
        raise ValueError(f"Listes images manquantes dans {path.name} : {missing}")

    for folder, dm in out.items():
        n_vis = sum(1 for d in dm.values() if d == "VIS")
        n_nir = sum(1 for d in dm.values() if d == "NIR")
        if n_vis != 20 or n_nir != 20:
            sp = FOLDER_TO_SP[folder]
            raise ValueError(
                f"{sp} ({folder}) : attendu 20 VIS + 20 NIR, obtenu {n_vis}+{n_nir}"
            )

    return out


DOMAIN_BY_FOLDER: Dict[str, Dict[str, str]] = load_domain_by_folder()


def image_domain(folder: str, bmp_name: str) -> Optional[str]:
    """Retourne 'VIS', 'NIR', ou None si l'image n'est pas dans le protocole test."""
    return DOMAIN_BY_FOLDER.get(folder, {}).get(bmp_name)


def is_test_image(folder: str, bmp_name: str) -> bool:
    return image_domain(folder, bmp_name) is not None


def split_counts() -> Dict[str, int]:
    n_vis = n_nir = 0
    for dm in DOMAIN_BY_FOLDER.values():
        for d in dm.values():
            if d == "VIS":
                n_vis += 1
            else:
                n_nir += 1
    return {"vis": n_vis, "nir": n_nir, "total": n_vis + n_nir}


if __name__ == "__main__":
    c = split_counts()
    print("Protocole common_helpers.py")
    print(f"  VIS : {c['vis']}")
    print(f"  NIR : {c['nir']}")
    print(f"  Total : {c['total']}")
    for folder in sorted(DOMAIN_BY_FOLDER):
        sp = FOLDER_TO_SP[folder]
        dm = DOMAIN_BY_FOLDER[folder]
        print(f"  {sp:2s} ({folder}): {sum(d=='VIS' for d in dm.values())} VIS, "
              f"{sum(d=='NIR' for d in dm.values())} NIR")
