# Phase Function Lab

Petite bibliothèque Python pour calculer, contrôler et comparer des fonctions de phase de diffusion dans le cadre du transfert radiatif.

## Principes

- Variable angulaire commune : `mu = cos(theta)`.
- Convention de normalisation : `norm="4pi"`, donc
  \[
  \int_{-1}^{1} p(\mu)\,d\mu = 2.
  \]
- Les modèles (Mie, Henyey-Greenstein, ...) sont séparés des études paramétriques.
- Les longueurs d'onde et les rayons sont exprimés en micromètres (`µm`).
- Le paramètre de taille Mie est \(x=2\pi r/\lambda\), avec `r` et `lambda` dans la même unité.

## Installation

Depuis la racine du projet :

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Données optiques

Le projet ne redistribue pas `water_hale.txt` : place ton fichier dans `data/water_hale.txt`.
Format attendu : trois colonnes numériques, sans en-tête obligatoire :

```text
lambda_um   n   k
```

Les longueurs d'onde doivent être en µm. Les valeurs sont triées lors du chargement. L'interpolation est linéaire et toute extrapolation est refusée par défaut.

La convention de signe de l'indice complexe utilisée ici est `m = n - 1j*k`, comme dans le script initial et dans l'appel Miepython correspondant.

## Démarrage rapide

```python
import numpy as np
from phasefunc import load_optical_constants, compute_mie_phase
from phasefunc.metrics import phase_metrics

optics = load_optical_constants("data/water_hale.txt")
wavelength_um = 0.55
radius_um = 25.0

theta = np.linspace(0.0, 180.0, 18001)
mu = np.cos(np.deg2rad(theta))

result = compute_mie_phase(
    wavelength_um=wavelength_um,
    mu=mu,
    optical_constants=optics,
    radius_um=radius_um,
)

metrics = phase_metrics(mu, result.p)
print("x =", result.x)
print("g (Mie) =", result.g_mie)
print("g (intégré) =", metrics.g)
print("normalisation =", metrics.normalization)
```

On peut aussi fournir directement `x` plutôt que `radius_um` :

```python
result = compute_mie_phase(
    wavelength_um=0.55,
    mu=mu,
    optical_constants=optics,
    x=2*np.pi*25/0.55,
)
```

Il faut fournir exactement l'un des deux : `radius_um` ou `x`.

## Exemples d'études

Les scripts dans `examples/` sont des points de départ autonomes :

- `study_single.py` : un cas Mie.
- `study_x.py` : plusieurs rayons à longueur d'onde fixe.
- `study_lambda.py` : plusieurs longueurs d'onde à rayon physique fixe.
- `study_angle.py` : comparaison de grilles angulaires.
- `study_models.py` : comparaison Mie / Henyey-Greenstein.
- `study_legendre.py` : coefficients de Legendre de Mie et HG, erreur de troncature.

Exécuter depuis la racine du projet :

```bash
python examples/study_single.py
```

Modifier les paramètres au début de chaque script. Les exemples Mie attendent `data/water_hale.txt`.

## Tests

```bash
pytest
```

Les tests unitaires couvrent notamment la normalisation de Henyey-Greenstein, le calcul du facteur d'asymétrie et les contrôles de grille angulaire. Le test Mie d'intégration est optionnel car il nécessite un fichier de constantes optiques réel.

## Convention numérique importante

Les fonctions de modèle acceptent `mu` sous forme de tableau fini, réel, compris dans `[-1, 1]`. L'ordre des points est conservé dans le tableau de sortie. Les intégrations, elles, trient les points par `mu` avant d'intégrer. Une grille angulaire insuffisamment fine peut sous-estimer le pic avant de la fonction de phase : le script `study_angle.py` sert précisément à étudier cette convergence.

## Projection de Legendre

Convention : `p(mu) = sum_l chi_l P_l(mu)`, `chi_l = (2l+1)/2 * int p P_l dmu`, donc `chi_0 = 1`, `chi_1 = 3g`, et `chi_l = (2l+1) g^l` pour HG. Pour Mie, p est un polynôme exact de degré `2*nmax` : une quadrature de Gauss-Legendre à `2*nmax + 20` noeuds donne tous les `chi_l` sans erreur de quadrature (`phasefunc.legendre`). L'erreur L2 de troncature se calcule par Parseval, sans reconstruire p.
