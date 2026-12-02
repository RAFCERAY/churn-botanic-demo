"""Streamlit entry point for the Churn Botanic portfolio demonstration."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve

from src.churn_demo import FEATURE_LABELS, FEATURES, TARGET, build_demo_data, fit_demo_model


st.set_page_config(page_title="Churn Botanic · Attrition client", page_icon="🌿", layout="wide")

STATUS_LABELS = {0: "Actif en 2017", 1: "Aucun achat en 2017"}
STATUS_COLORS = {"Actif en 2017": "#267047", "Aucun achat en 2017": "#a64f29"}


@st.cache_resource
def load_demo():
    data = build_demo_data()
    model, y_test, probabilities = fit_demo_model(data)
    return data, model, y_test, probabilities


def attrition_by_group(data, group):
    rates = data.groupby(group)[TARGET].agg(taux="mean", effectif="size").reset_index()
    rates["taux"] *= 100
    return rates.sort_values("taux", ascending=False)


def display_groups(rates, column, label):
    figure = px.bar(
        rates, x=column, y="taux", hover_data={"effectif": True, "taux": ":.1f"},
        labels={column: label, "taux": "Taux d’attrition (%)", "effectif": "Effectif"},
        template="plotly_white", color_discrete_sequence=["#267047"]
    )
    figure.update_yaxes(rangemode="tozero")
    st.plotly_chart(figure)


data, model, y_test, probabilities = load_demo()

st.title("🌿 Churn Botanic")
st.markdown("Démonstration sur **5 000 profils simulés**. Le modèle estime l’absence d’achat en 2017 à partir de l’activité connue fin 2016, pour des profils avec au moins deux tickets en 2016.")
tab_names = ["Vue globale", "Évaluation du modèle", "Tester un profil fictif", "Analyse par segment"]
tabs = st.tabs(tab_names)

with tabs[0]:
    churn_count = int(data[TARGET].sum())
    clients, churn, rate = st.columns(3)
    clients.metric("Profils simulés", f"{len(data):,}".replace(",", " "))
    churn.metric("Profils sans achat en 2017", f"{churn_count:,}".replace(",", " "))
    rate.metric("Attrition simulée", f"{data[TARGET].mean():.1%}".replace(".", ","))

    labeled = data.assign(Statut=data[TARGET].map(STATUS_LABELS))
    counts = labeled["Statut"].value_counts().rename_axis("Statut").reset_index(name="Effectif")
    distribution, basket = st.columns(2)
    with distribution:
        st.subheader("Statut en 2017")
        st.plotly_chart(px.pie(
            counts, names="Statut", values="Effectif", hole=0.45,
            color="Statut", color_discrete_map=STATUS_COLORS
        ))
    with basket:
        st.subheader("Panier moyen en 2016")
        st.plotly_chart(px.box(
            labeled, x="Statut", y="PANIER_MOYEN", color="Statut", points=False,
            labels={"PANIER_MOYEN": "Panier moyen (€)"}, color_discrete_map=STATUS_COLORS
        ).update_layout(showlegend=False))

    st.subheader("Nombre de tickets en 2016")
    st.plotly_chart(px.histogram(
        labeled, x="NB_TICKETS", color="Statut", barmode="overlay",
        labels={"NB_TICKETS": "Tickets en 2016"}, color_discrete_map=STATUS_COLORS
    ).update_yaxes(title="Effectif"))

with tabs[1]:
    test_size = f"{len(y_test):,}".replace(",", " ")
    st.caption(
        "Régression logistique avec standardisation ajustée sur le jeu d’entraînement. "
        f"Jeu de test distinct de {test_size} profils simulés, stratifié sur le statut."
    )
    threshold = st.slider("Seuil d’alerte", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    predictions = probabilities >= threshold

    roc, avg_precision, recall, precision = st.columns(4)
    roc.metric("ROC AUC", f"{roc_auc_score(y_test, probabilities):.3f}")
    avg_precision.metric("Précision moyenne (AP)", f"{average_precision_score(y_test, probabilities):.3f}")
    recall.metric("Rappel au seuil choisi", f"{recall_score(y_test, predictions):.1%}".replace(".", ","))
    precision.metric("Précision au seuil choisi", f"{precision_score(y_test, predictions, zero_division=0):.1%}".replace(".", ","))
    baseline = f"{y_test.mean():.1%}".replace(".", ",")
    st.caption(f"La précision moyenne de référence sans pouvoir de classement est de {baseline}.")
    if not predictions.any():
        st.caption("Aucune alerte à ce seuil dans le jeu de test.")

    curve, matrix = st.columns(2)
    with curve:
        st.subheader("Courbe ROC")
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        figure = go.Figure()
        figure.add_scatter(x=fpr, y=tpr, name="Modèle", mode="lines", line={"color": "#267047"})
        figure.add_scatter(x=[0, 1], y=[0, 1], name="Hasard", mode="lines", line={"color": "#68746c", "dash": "dash"})
        figure.update_layout(
            template="plotly_white", xaxis_title="Taux de fausses alertes",
            yaxis_title="Taux de détection", yaxis_range=[0, 1], xaxis_range=[0, 1]
        )
        st.plotly_chart(figure)
    with matrix:
        st.subheader("Matrice de confusion")
        st.plotly_chart(px.imshow(
            confusion_matrix(y_test, predictions, labels=[0, 1]),
            x=["Pas d’alerte", "Alerte"], y=["Actif", "Attrition"], text_auto=True,
            labels={"x": "Alerte du modèle", "y": "Statut simulé", "color": "Effectif"},
            color_continuous_scale="Greens", aspect="auto"
        ))

    st.subheader("Coefficients du modèle")
    importance = pd.DataFrame({
        "Indicateur": [FEATURE_LABELS[name] for name in FEATURES],
        "Coefficient": model.named_steps["logisticregression"].coef_[0],
    })
    st.plotly_chart(px.bar(
        importance, x="Coefficient", y="Indicateur", orientation="h",
        template="plotly_white", color_discrete_sequence=["#267047"]
    ))
    st.caption("Les coefficients décrivent les associations apprises dans cette simulation.")

with tabs[2]:
    st.subheader("Activité du profil à fin 2016")
    with st.form("scenario"):
        first, second = st.columns(2)
        with first:
            tickets = st.number_input("Tickets en 2016", min_value=2, max_value=25, value=5)
            basket_size = st.number_input("Panier moyen (€)", min_value=8.0, max_value=200.0, value=40.0)
        with second:
            recency = st.number_input("Jours depuis le dernier achat", min_value=1, max_value=330, value=90)
            membership = st.number_input("Ancienneté d’adhésion (ans)", min_value=1.0, max_value=18.0, value=4.0, step=0.1)
        submitted = st.form_submit_button("Calculer le score", type="primary")

    if submitted:
        scenario = pd.DataFrame([[tickets, basket_size, recency, membership]], columns=FEATURES)
        probability = model.predict_proba(scenario)[0, 1]
        status = "Alerte simulée" if probability >= threshold else "Pas d’alerte simulée"
        score = f"{probability:.1%}".replace(".", ",")
        st.metric(status, score)
        st.caption(f"Le seuil appliqué à cet exemple est de {threshold:.0%}.")

with tabs[3]:
    st.caption("Les régions et les univers sont simulés indépendamment du statut. Les écarts illustrent la lecture des indicateurs.")
    for column, label in [("REGION", "Région simulée"), ("UNIVERS", "Univers simulé")]:
        st.subheader(label)
        display_groups(attrition_by_group(data, column), column, label)
