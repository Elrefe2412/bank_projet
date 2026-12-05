"""
Application Streamlit — Prédiction du churn client (banque)
Charge le pipeline entraîné (prétraitement + rééquilibrage + modèle,
sauvegardé via joblib) et ses métadonnées (seuil de décision, métriques),
puis permet de scorer un client saisi manuellement ou un fichier CSV
de plusieurs clients.

Arborescence attendue (celle produite par le notebook) :
    model_artifacts/
        Bank_churn_pipeline.joblib
        Bank_churn_metadata.json
    streamlit_app.py   <- ce fichier

Lancement :
    streamlit run streamlit_app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit_antd_components as sac


# Configuration de la page
st.set_page_config(
    page_title="Prédiction du churn client — Banque",
    page_icon="https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/svg/1f4c9.svg",
    layout="centered",
)

ARTIFACTS_DIR = Path(__file__).parent / "model_artifacts"
PIPELINE_PATH = ARTIFACTS_DIR / "Bank_churn_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "Bank_churn_metadata.json"

# Valeurs catégorielles exactes du dataset d'entraînement (Customer-Churn-Records)
OPTIONS = {
    "Geography": ["France", "Germany", "Spain"],
    "Gender": ["Female", "Male"],
    "Card Type": ["DIAMOND", "GOLD", "PLATINUM", "SILVER"],
}

# Colonnes fournies par l'utilisateur (celles du dataset, sans Exited ni Complain).
# NumOfProducts est converti en ProductsCat (catégorielle) avant la prédiction,
# exactement comme dans le notebook.
FEATURE_COLUMNS = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
    "Satisfaction Score", "Card Type", "Point Earned",
]


# Chargement du pipeline et des métadonnées (mis en cache)
@st.cache_resource
def charger_pipeline():
    if not PIPELINE_PATH.exists():
        return None
    return joblib.load(PIPELINE_PATH)


@st.cache_data
def charger_metadata():
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


pipeline = charger_pipeline()
metadata = charger_metadata()

# En-tête
sac.alert(
    label="Prédiction du churn client",
    description="Estime la probabilité qu'un client quitte la banque, à partir du pipeline entraîné (prétraitement + rééquilibrage + modèle).",
    color="blue",
    icon=True,
)

if pipeline is None or metadata is None:
    st.error(
        "Artefacts introuvables. Placez `Bank_churn_pipeline.joblib` et "
        "`Bank_churn_metadata.json` dans un dossier `model_artifacts/` à côté de ce script "
        "(c'est l'emplacement où le notebook les sauvegarde)."
    )
    st.write("Dossier recherché par l'application :")
    st.code(str(ARTIFACTS_DIR))
    st.write(f"Existe : {ARTIFACTS_DIR.exists()} — pipeline trouvé : {PIPELINE_PATH.exists()} — métadonnées trouvées : {METADATA_PATH.exists()}")
    if ARTIFACTS_DIR.exists():
        st.write("Contenu du dossier :", [p.name for p in ARTIFACTS_DIR.iterdir()])
    st.stop()

seuil_defaut = metadata.get("seuil_decision", 0.5)

# Section modèle chargé
with st.expander("À propos du modèle chargé"):
    st.write(f"**Modèle** : {metadata.get('modele', 'inconnu')}")
    st.write(f"**Rééquilibrage** : {metadata.get('resampling', 'inconnu')}")
    metriques = metadata.get("metriques_test", {})
    if metriques:
        cols = st.columns(len(metriques))
        for col, (k, v) in zip(cols, metriques.items()):
            col.metric(k, f"{v:.3f}" if isinstance(v, float) else str(v))
    st.caption(f"Seuil de décision (optimisé F2 sur le jeu d'entraînement) : {seuil_defaut:.2f}")

st.divider()

# Seuil de décision ajustable
st.markdown("### Seuil de décision")
seuil = st.slider(
    "Seuil au-delà duquel un client est classé « à risque de départ »",
    min_value=0.0, max_value=1.0,
    value=float(seuil_defaut), step=0.01,
    help=(
        f"Le seuil optimisé lors de l'entraînement (métrique F2) est {seuil_defaut:.2f}. "
        "Le baisser détecte plus de départs mais génère plus de fausses alertes ; "
        "le monter fait l'inverse."
    ),
)
if abs(seuil - seuil_defaut) < 1e-9:
    st.caption(f"Seuil par défaut du modèle : {seuil_defaut:.2f}")
else:
    st.caption(f"Seuil modifié manuellement (valeur du modèle : {seuil_defaut:.2f})")

st.divider()

# Deux modes : saisie manuelle d'un client, ou import CSV pour plusieurs clients
mode = st.radio("Mode", ["Client unique (formulaire)", "Plusieurs clients (fichier CSV)"], horizontal=True)


def predire(df_clients: pd.DataFrame, seuil: float) -> pd.DataFrame:
    """Applique le pipeline et retourne le DataFrame enrichi des prédictions."""
    entree = df_clients.copy()
    # Même transformation qu'à l'entraînement : NumOfProducts -> ProductsCat
    entree["ProductsCat"] = entree["NumOfProducts"].astype(int).astype(str)
    entree = entree.drop(columns=["NumOfProducts"])

    proba = pipeline.predict_proba(entree)[:, 1]
    resultat = df_clients.copy()
    resultat["probabilite_churn"] = proba
    resultat["prediction"] = (proba >= seuil).astype(int)
    resultat["prediction_label"] = resultat["prediction"].map({0: "Reste", 1: "Churn (à risque)"})
    return resultat


# MODE 1 : formulaire pour un client unique
if mode == "Client unique (formulaire)":
    sac.alert(
        label="Informations du client",
        description="Renseignez les caractéristiques du client.",
        color="blue",
        icon="person",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        geography = st.selectbox("Pays", OPTIONS["Geography"])
        gender = st.selectbox("Genre", OPTIONS["Gender"])
        age = st.number_input("Âge", min_value=18, max_value=100, value=40)
        tenure = st.number_input("Ancienneté (années)", min_value=0, max_value=10, value=5)

    with col2:
        credit_score = st.number_input("Score de crédit", min_value=300, max_value=850, value=650)
        balance = st.number_input("Solde du compte", min_value=0.0, value=0.0, step=1000.0)
        estimated_salary = st.number_input("Salaire estimé", min_value=0.0, value=100000.0, step=1000.0)
        num_products = st.selectbox("Nombre de produits", [1, 2, 3, 4])

    with col3:
        has_card = st.selectbox("Carte de crédit", ["Oui", "Non"])
        is_active = st.selectbox("Membre actif", ["Oui", "Non"])
        card_type = st.selectbox("Type de carte", OPTIONS["Card Type"])
        satisfaction = st.selectbox("Score de satisfaction", [1, 2, 3, 4, 5], index=2)
        points = st.number_input("Points gagnés", min_value=0, max_value=1000, value=500)

    if st.button("Prédire", icon=":material/search:", type="primary"):
        st.session_state["client_predit"] = True

    if st.session_state.get("client_predit"):
        client = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": 1 if has_card == "Oui" else 0,
            "IsActiveMember": 1 if is_active == "Oui" else 0,
            "EstimatedSalary": estimated_salary,
            "Satisfaction Score": satisfaction,
            "Card Type": card_type,
            "Point Earned": points,
        }])[FEATURE_COLUMNS]

        resultat = predire(client, seuil)
        proba = resultat.loc[0, "probabilite_churn"]
        est_churn = resultat.loc[0, "prediction"] == 1

        st.divider()
        if est_churn:
            st.error(f"Client à risque de départ — probabilité estimée : **{proba:.1%}**")
        else:
            st.success(f"Client jugé stable — probabilité de départ estimée : **{proba:.1%}**")

        st.progress(min(float(proba), 1.0))
        st.caption(f"Seuil de décision utilisé : {seuil:.2f}")

# MODE 2 : import CSV pour scorer plusieurs clients d'un coup
else:
    sac.alert(
        label="Import d'un fichier CSV",
        description="Le fichier doit contenir les colonnes suivantes (mêmes noms que le dataset d'entraînement) : "
                    + ", ".join(FEATURE_COLUMNS)
                    + ". Les autres colonnes (Exited, Complain, CustomerId, etc.) sont ignorées.",
        color="green",
        icon="upload_file",
    )

    fichier = st.file_uploader("Choisir un fichier CSV", type=["csv"])

    if fichier is not None:
        df_import = pd.read_csv(fichier)

        colonnes_manquantes = [c for c in FEATURE_COLUMNS if c not in df_import.columns]
        if colonnes_manquantes:
            st.error(f"Colonnes manquantes dans le fichier : {colonnes_manquantes}")
        else:
            df_import = df_import[FEATURE_COLUMNS].copy()

            # Les colonnes numériques doivent être valides ; NumOfProducts doit valoir 1 à 4
            for col in df_import.columns.difference(["Geography", "Gender", "Card Type"]):
                df_import[col] = pd.to_numeric(df_import[col], errors="coerce")

            invalides = (
                df_import.isna().any(axis=1)
                | ~df_import["NumOfProducts"].isin([1, 2, 3, 4])
                | ~df_import["Geography"].isin(OPTIONS["Geography"])
                | ~df_import["Gender"].isin(OPTIONS["Gender"])
                | ~df_import["Card Type"].isin(OPTIONS["Card Type"])
            )
            if invalides.sum():
                st.warning(f"{int(invalides.sum())} ligne(s) invalide(s) ou incomplète(s) seront ignorées.")
                df_import = df_import[~invalides]

            if st.button("Scorer tous les clients", icon=":material/query_stats:", type="primary"):
                st.session_state["lot_score"] = True

            if st.session_state.get("lot_score"):
                if df_import.empty:
                    st.error("Aucune ligne valide à scorer.")
                    st.stop()

                resultat = predire(df_import, seuil)

                nb_churn = int(resultat["prediction"].sum())
                nb_total = len(resultat)
                col1, col2, col3 = st.columns(3)
                col1.metric("Clients analysés", nb_total)
                col2.metric("Clients à risque", nb_churn)
                col3.metric("Taux à risque", f"{nb_churn / nb_total:.1%}")

                st.divider()
                st.dataframe(
                    resultat[["probabilite_churn", "prediction_label"] + FEATURE_COLUMNS]
                    .sort_values("probabilite_churn", ascending=False)
                    .reset_index(drop=True),
                    use_container_width=True,
                )

                csv_export = resultat.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Télécharger les résultats (CSV)",
                    data=csv_export,
                    file_name="predictions_churn.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

st.divider()
st.caption(
    "Le seuil de décision (F2) privilégie le rappel : il génère volontairement plus de "
    "fausses alertes pour rater le moins de clients sur le départ que possible. "
    "Adaptez-le à la capacité réelle de contact de l'équipe de rétention."
)