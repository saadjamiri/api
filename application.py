# api_prediction.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

#  Charger le modèle et les colonnes encodées
# Ces fichiers sont nécessaires pour la prédiction
model = joblib.load("model.joblib")
model_columns = joblib.load("columns.joblib")

#  Initialiser l'application Flask
application = Flask(__name__)

#  Créer un point de terminaison de prédiction
@application.route("/predict", methods=["POST"])
def predict_score():
    try:
        # Récupérer les données envoyées dans la requête POST
        data = request.get_json(force=True)
        client_data_dict = data['client_data']
        
        # Convertir les données en DataFrame Pandas
        # L'API s'attend à recevoir un dictionnaire
        X_client_input = pd.DataFrame([client_data_dict])

        # Encodage des données pour qu'elles correspondent au format du modèle
        X_client_encoded = pd.get_dummies(X_client_input)
        
        # S'assurer que les colonnes sont dans le même ordre que celles du modèle
        # Les colonnes manquantes seront remplies avec des zéros
        X_client_encoded = X_client_encoded.reindex(columns=model_columns, fill_value=0)
        
        #  Effectuer la prédiction
        proba = model.predict_proba(X_client_encoded)[0, 1]

        #  Renvoyer le résultat en JSON
        return jsonify({
            "score": float(proba),
            "message": "Prédiction réussie"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

