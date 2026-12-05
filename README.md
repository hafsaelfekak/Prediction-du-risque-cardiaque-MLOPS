# Pipeline MLOps explicable : prédiction du risque cardiaque

ENSAM Rabat, filière INDIA, module MLOps et Cloud computing, Pr. El Qadi.

> Prototype académique. Ce n'est pas un dispositif médical et il ne sert pas au diagnostic.

## Démarrage en 3 commandes
Avec Python 3.13, dans un environnement virtuel activé :

```bash
pip install -r requirements-dev.txt
python -m heart.train
uvicorn heart.app:app
```

API : http://127.0.0.1:8000/docs

Les données doivent être dans `data/raw/processed.cleveland.data`
(sinon : `python scripts/download_data.py`).

## Autres commandes
```bash
pytest -v
python -m monitoring.drift_report
mlflow ui --backend-store-uri sqlite:///mlflow.db
docker build -t heart-risk-api .
```

## Structure
| Chemin | Rôle |
|---|---|
| `src/heart/train.py` | Entraînement XGBoost, MLflow, résumé SHAP global |
| `src/heart/app.py` | API FastAPI : probabilité et top 3 des facteurs SHAP |
| `monitoring/drift_report.py` | PSI et KS (données et distributions SHAP), Evidently |
| `tests/test_shap_consistency.py` | Cohérence de l'explainer rechargé |
| `.github/workflows/ci.yml` | Lint, entraînement, contrôle SHAP, tests, Docker |

## Pipeline MLOps
1. Validation des données et empreinte SHA-256.
2. Validation croisée, choix du seuil sur les prédictions hors échantillon.
3. Seuil de qualité (AUC et rappel dans `config.yaml`).
4. Modèle **et explainer** versionnés dans le registre MLflow (alias `champion`).
5. Valeurs SHAP de référence enregistrées, puis comparées à celles de l'explainer rechargé.
6. CI : contrôle du classement SHAP, tests, image Docker.
7. Surveillance : dérive des données, des explications et des décisions, avec des seuils
   calibrés par bootstrap (5 % de fausses alertes pour chaque signal).

L'AUC et le rappel des lots simulés sont indicatifs et optimistes, car les lots sont tirés
des données d'entraînement. Le pipeline livre une image testée mais ne la déploie pas.

## Conformité médicale
- **Confidentialité :** les données de santé sont sensibles (loi 09-08 et CNDP au Maroc,
  article 9 du RGPD). Autorisation, finalité, durée de conservation et transferts à l'étranger
  sont à étudier avant tout usage réel.
- **Réglementation :** un tel logiciel pourrait relever du règlement (UE) 2017/745 sur les
  dispositifs médicaux et de l'AI Act (système à haut risque).
- **Traçabilité :** le journal `logs/audit.jsonl` enregistre l'identifiant de requête, les
  versions du modèle et de l'explainer, la décision et les facteurs, sans identité du patient.
  Un simple fichier reste modifiable : prévoir un stockage protégé.
- **Supervision humaine :** le clinicien garde la décision. SHAP décrit le modèle, pas la causalité.
- **Limites :** environ 300 patients, un seul centre, pas de validation externe, biais possibles
  selon le sexe et l'âge.

## Résultats
[À compléter avec `reports/model_card.md` et `reports/drift_summary.csv`]

## Données
Janosi, Steinbrunn, Pfisterer, Detrano. Heart Disease, UCI Machine Learning Repository.
https://doi.org/10.24432/C52P4X (CC BY 4.0).

## Équipe
[Noms]
