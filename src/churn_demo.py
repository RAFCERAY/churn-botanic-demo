"""Reproducible, synthetic churn demonstration."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "NB_TICKETS",
    "PANIER_MOYEN",
    "ANCIENNETE_DERNIERE_VISITE",
    "ANCIENNETE_ADHESION_ANS",
]
FEATURE_LABELS = {
    "NB_TICKETS": "Tickets en 2016",
    "PANIER_MOYEN": "Panier moyen en 2016",
    "ANCIENNETE_DERNIERE_VISITE": "Jours depuis le dernier achat",
    "ANCIENNETE_ADHESION_ANS": "Ancienneté d’adhésion",
}
TARGET = "ATTRITION"


def build_demo_data():
    """Generate an independent cohort using only artificial distributions."""
    rng = np.random.default_rng(42)
    size = 5_000
    visits = np.clip(rng.negative_binomial(3, 0.4, size=size) + 2, 2, 25)
    basket = np.clip(rng.lognormal(3.75, 0.55, size=size), 8, 200).round(2)
    recency = np.clip(rng.gamma(2.2, 50, size=size) / (1 + 0.09 * (visits - 2)), 1, 330).round().astype(int)
    membership = np.clip(rng.gamma(2.4, 2, size=size), 1, 18).round(1)

    # Simulate the following year's outcome from pre-cutoff activity and random noise.
    log_odds = -1.7 + 0.013 * (recency - 75) - 0.16 * (visits - 6) - 0.07 * (membership - 4)
    probability = 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame({
        "NB_TICKETS": visits,
        "PANIER_MOYEN": basket,
        "ANCIENNETE_DERNIERE_VISITE": recency,
        "ANCIENNETE_ADHESION_ANS": membership,
        "REGION": rng.choice(["Nord", "Sud", "Est", "Ouest"], size=size),
        "UNIVERS": rng.choice(["Jardin", "Maison", "Animalerie"], size=size),
        TARGET: rng.binomial(1, probability),
    })


def fit_demo_model(data):
    features = data[FEATURES]
    target = data[TARGET]
    train, test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000))
    model.fit(train, y_train)
    return model, y_test, model.predict_proba(test)[:, 1]
