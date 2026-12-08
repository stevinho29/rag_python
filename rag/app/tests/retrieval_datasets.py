"""Registre des jeux de données de retrieval.

- `tuning` : sert à déterminer les paramètres et les seuils (ex. `distance_max`).
- `final`  : sert à mesurer les performances finales avec les paramètres figés.

Sélection via la variable d'environnement `RETRIEVAL_DATASET` (défaut : `tuning`).
Pour ajouter un jeu, créer un module avec `RETRIEVAL_DOCUMENTS` et
`RETRIEVAL_QUESTIONS`, puis l'enregistrer ci-dessous.
"""

import os

from app.tests import retrieval_final_data, retrieval_test_data

RETRIEVAL_DATASETS = {
    "tuning": {
        "documents": retrieval_test_data.RETRIEVAL_DOCUMENTS,
        "questions": retrieval_test_data.RETRIEVAL_QUESTIONS,
    },
    "final": {
        "documents": retrieval_final_data.RETRIEVAL_DOCUMENTS,
        "questions": retrieval_final_data.RETRIEVAL_QUESTIONS,
    },
}

DEFAULT_DATASET = "tuning"


def get_dataset_name() -> str:
    name = os.getenv("RETRIEVAL_DATASET", DEFAULT_DATASET)
    if name not in RETRIEVAL_DATASETS:
        raise ValueError(
            f"RETRIEVAL_DATASET={name!r} inconnu, choisir parmi {sorted(RETRIEVAL_DATASETS)}"
        )
    return name


def get_dataset(name: str | None = None) -> dict:
    return RETRIEVAL_DATASETS[name or get_dataset_name()]
