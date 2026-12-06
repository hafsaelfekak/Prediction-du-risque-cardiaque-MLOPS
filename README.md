# Pipeline MLOps explicable pour la prédiction du risque cardiaque


> Prototype académique d'aide à la décision. Ce n'est pas un dispositif médical et il ne doit pas
> être utilisé pour un diagnostic ou un traitement.

## 1. Objectif

Un pipeline automatisé, versionné et traçable qui prédit le risque de maladie cardiaque avec
XGBoost, explique chaque prédiction avec SHAP et surveille la dérive des données, des
explications et des décisions.

**Question étudiée :** la dérive des explications peut-elle alerter avant que le modèle ne
change ses décisions ?

## 2. Démarrage en 3 commandes

Prérequis : Python 3.13, dans un environnement virtuel activé.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell : .\.venv\Scripts\Activate.ps1
```

Puis, depuis la racine du projet :

```bash
pip install -r requirements-dev.txt   # 1. Installer
python -m heart.train                 # 2. Entraîner, évaluer et versionner
uvicorn heart.app:app                 # 3. Servir l'API
```

Documentation interactive : http://127.0.0.1:8000/docs
(si le port est indisponible, ajouter `--port <numéro>`).

### Commandes complémentaires

```bash
pytest -v                                          # tests
ruff check src tests scripts monitoring            # qualité du code
python -m monitoring.drift_report                  # rapports de dérive
mlflow ui --backend-store-uri sqlite:///mlflow.db  # suivi des expériences
docker build -t heart-risk-api .                   # image (après l'entraînement)
docker run -p 8000:8000 heart-risk-api
```

## 3. Structure du projet

```text
├── .github/workflows/ci.yml         # pipeline CI
├── data/raw/                        # jeu de données Cleveland
├── monitoring/drift_report.py       # dérive : PSI, KS, rapports Evidently
├── scripts/                         # téléchargement des données
├── src/heart/
│   ├── data.py                      # chargement, validation, découpage
│   ├── train.py                     # entraînement et suivi MLflow
│   ├── explain.py                   # explications SHAP
│   ├── model_card.py                # fiche du modèle
│   ├── artifacts.py                 # chargement du modèle et de l'explainer
│   ├── config.py                    # configuration
│   └── app.py                       # API FastAPI
├── tests/                           # données, modèle, SHAP, dérive, API
├── config.yaml                      # paramètres
└── Dockerfile
```

## 4. Pipeline MLOps

```mermaid
flowchart LR
    D[Données] --> V[Validation]
    V --> T[Entraînement XGBoost]
    T --> M[(MLflow : runs et registre)]
    T --> G{Seuil de qualité}
    G -->|réussi| C[Alias champion]
    T --> A[Modèle et explainer]
    A --> API[API FastAPI]
    API --> L[(Journal d'audit)]
    A --> S[Surveillance de la dérive]
```

| Étape | Description |
|---|---|
| Données | Contrôle du schéma et des plages de valeurs, empreinte SHA-256, découpage stratifié 80/20 |
| Entraînement | Recherche d'hyperparamètres, validation croisée à 5 plis, seed fixe |
| Décision | Seuil choisi sur les prédictions hors échantillon, avec un rappel cible de 0,90 |
| Qualité | AUC de test ≥ 0,80 et rappel ≥ 0,75 |
| Versionnement | Modèle `heart-risk-xgb` et explainer `heart-risk-explainer` dans le registre MLflow |
| Explicabilité | Résumé SHAP global et explication de chaque prédiction |
| Cohérence SHAP | Comparaison des explainers rechargés avec les valeurs de l'entraînement, contrôle du classement, additivité, stabilité par rééchantillonnage |
| Intégration continue | Lint, entraînement, contrôle SHAP, tests, rapport de dérive, construction et test de l'image Docker |
| Documentation | Fiche du modèle générée à chaque entraînement |

La CI s'exécute à chaque push, à chaque pull request et chaque lundi. Elle produit une image
Docker testée ; le déploiement sur un serveur n'est pas inclus.

## 5. API

| Route | Méthode | Rôle |
|---|---|---|
| `/health` | GET | État du service et version du modèle |
| `/model-info` | GET | Versions, run, empreinte des données, seuil, métriques |
| `/predict` | POST | Probabilité, décision et 3 principaux facteurs SHAP |

Exemple de requête :

```json
{"age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
 "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6}
```

Les entrées invalides sont rejetées (code 422). Si la variable d'environnement `API_KEY` est
définie, les routes `/predict` et `/model-info` exigent l'en-tête `X-API-Key`.

Les valeurs SHAP sont exprimées en log-odds : une valeur positive augmente le score de risque,
une valeur négative le diminue.

## 6. Résultats

### Modèle (jeu de test : 61 patients)

| Métrique | Valeur |
|---|---|
| AUC en validation croisée | 0,902 |
| AUC en test | 0,935 (IC 95 % : 0,869 à 0,982) |
| Rappel | 0,964 |
| Spécificité | 0,636 |
| Précision | 0,692 |
| F1 | 0,806 |
| Exactitude | 0,787 |
| Score de Brier | 0,109 |
| Seuil de décision | 0,286 |

Le seuil privilégie la détection des malades (1 faux négatif), au prix de 12 faux positifs.

### Dérive simulée (taux d'alerte, lots de 100 patients, 500 répétitions)

| Scénario (intensité) | Données | Explications SHAP | Décisions |
|---|---|---|---|
| Aucune dérive (0) | 6 % | 3 % | 3 % |
| Vieillissement (0,25) | 58 % | 24 % | 4 % |
| Vieillissement (0,50) | 100 % | 86 % | 9 % |
| Cholestérol (0,25) | 83 % | 68 % | 2 % |
| Cholestérol (0,50) | 100 % | 100 % | 4 % |
| Symptômes (0,25) | 11 % | 11 % | 3 % |
| Symptômes (0,50) | 69 % | 66 % | 6 % |

Les seuils d'alerte sont calibrés par bootstrap sur des lots sans dérive, avec une cible de 5 %
de fausses alertes pour chaque signal.

**Interprétation :** dans ces simulations, la dérive des distributions SHAP alerte avant le
changement du taux de décisions positives, mais pas avant la dérive des données. Une alerte
SHAP n'implique pas nécessairement un changement important des décisions.

### Réponse aux alertes

| Alerte | Action |
|---|---|
| Données | Vérifier la qualité et les unités des données |
| Explications | Examiner les variables concernées avec un clinicien |
| Décisions | Investiguer rapidement et envisager de suspendre l'usage |
| Dérive confirmée avec de nouveaux diagnostics | Réentraîner, valider, puis approuver la nouvelle version |

## 7. Conformité médicale

Cette section présente des points d'attention et ne constitue pas un avis juridique.

### Cadre réglementaire à considérer

| Texte ou norme | Sujet |
|---|---|
| Loi marocaine 09-08 et CNDP | Protection des données personnelles ; les données de santé sont sensibles |
| RGPD (UE) | Données de santé (art. 9), décisions automatisées (art. 22), analyse d'impact (art. 35) |
| Règlement (UE) 2017/745 | Un logiciel à finalité médicale peut être un dispositif médical |
| AI Act, règlement (UE) 2024/1689 modifié | Une IA intégrée à un dispositif médical réglementé peut être à haut risque |
| ISO 13485, ISO 14971, IEC 62304 | Qualité, gestion des risques, cycle de vie du logiciel |

### Confidentialité et sécurité
- Avant tout usage réel : base légale, autorisations nécessaires, information et consentement
  des patients, finalité, durée de conservation et encadrement des transferts à l'étranger.
- Minimisation : le journal d'audit ne contient ni identité ni valeurs cliniques brutes.
- Une clé d'API peut être exigée. Un déploiement réel demande aussi le chiffrement TLS, la
  gestion des rôles, la limitation du débit et un stockage protégé des journaux.

### Traçabilité

| Question d'audit | Élément de preuve |
|---|---|
| Quelles données ? | Empreinte SHA-256 enregistrée dans MLflow |
| Quels paramètres ? | `config.yaml` et paramètres enregistrés dans le run |
| Quel modèle et quel explainer ? | Versions du registre et identifiant de run |
| Quelle prédiction ? | `logs/audit.jsonl` : horodatage, identifiant de requête, versions, score, décision |
| Quels facteurs ? | Noms des 3 principales variables dans le journal |

### Supervision humaine
Le clinicien reste responsable de la décision et doit pouvoir contredire le modèle. SHAP décrit
le comportement du modèle et ne démontre pas une causalité médicale.

### Limites et risques
- Jeu de données petit, ancien et issu d'un seul centre ; aucune validation externe.
- Risque de biais selon le sexe et l'âge ; les sous-groupes comptent peu de patients.
- Les faux négatifs et les faux positifs restent possibles.
- La dérive est évaluée sur des scénarios simulés, avec des lots tirés des données
  d'entraînement.
- La surveillance des entrées ne détecte pas à elle seule un changement du lien entre les
  variables et la maladie ; des diagnostics confirmés sont nécessaires.
- Un usage clinique exigerait une validation clinique, une évaluation de la calibration, une
  analyse des risques et les procédures réglementaires applicables.

## 8. Données

Janosi A., Steinbrunn W., Pfisterer M., Detrano R. *Heart Disease*, UCI Machine Learning
Repository. https://doi.org/10.24432/C52P4X (licence CC BY 4.0). Sous-ensemble Cleveland,
303 observations, 13 variables ; la cible est binarisée (0 : absence, 1 à 4 : présence).

## 9. Équipe

- EL FEKAK HAFSA
- EL HOUR MAROUA