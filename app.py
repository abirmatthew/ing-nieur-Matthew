import os
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import cv2

# Configuration de l'application
app = Flask(__name__)
app.config["SECRET_KEY"] = "votre_cle_secrete_ici"
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload

# Créer le dossier d'upload s'il n'existe pas
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Extension de fichiers autorisées
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}

# Charger le modèle (à remplacer par votre modèle entraîné)
model = None


def load_model():
    """Charge le modèle de détection"""
    global model
    model_path = os.path.join("models", "best_model.h5")
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        print("Modèle chargé avec succès!")
    else:
        print(
            "Avertissement: Aucun modèle trouvé. Veuillez d'abord entraîner le modèle."
        )


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path, target_size=(224, 224)):
    """Prétraite l'image pour la prédiction"""
    img = image.load_img(image_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    return img_array


@app.route("/")
def index():
    """Page d'accueil"""
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload_file():
    """Gère le téléchargement des fichiers"""
    if request.method == "POST":
        # Vérifier si un fichier a été envoyé
        if "file" not in request.files:
            flash("Aucun fichier sélectionné")
            return redirect(request.url)

        file = request.files["file"]

        # Vérifier si le fichier est vide
        if file.filename == "":
            flash("Aucun fichier sélectionné")
            return redirect(request.url)

        # Vérifier l'extension du fichier
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            # Prédiction
            try:
                # Prétraiter l'image
                processed_image = preprocess_image(filepath)

                # Faire la prédiction
                prediction = model.predict(processed_image)
                confidence = float(prediction[0][0])

                # Déterminer le résultat
                result = "malignant" if confidence > 0.5 else "benign"
                confidence_percent = (
                    confidence * 100
                    if result == "malignant"
                    else (1 - confidence) * 100
                )

                return render_template(
                    "result.html",
                    filename=filename,
                    result=result,
                    confidence=round(confidence_percent, 2),
                )

            except Exception as e:
                flash(f"Erreur lors de la prédiction: {str(e)}")
                return redirect(request.url)

        flash(
            "Type de fichier non autorisé. Veuillez télécharger une image (PNG, JPG, JPEG)."
        )
        return redirect(request.url)

    return render_template("upload.html")


# Route pour l'API
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API pour les prédictions"""
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier fourni"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Aucun fichier sélectionné"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        try:
            processed_image = preprocess_image(filepath)
            prediction = model.predict(processed_image)
            confidence = float(prediction[0][0])

            result = "malignant" if confidence > 0.5 else "benign"
            confidence_percent = (
                confidence * 100 if result == "malignant" else (1 - confidence) * 100
            )

            return jsonify(
                {
                    "status": "success",
                    "prediction": result,
                    "confidence": round(confidence_percent, 2),
                    "filename": filename,
                }
            )

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return jsonify({"error": "Type de fichier non autorisé"}), 400


# Gestion des erreurs 404
@app.errorhandler(404)
def page_not_found(e):
    return render_template("404.html"), 404


if __name__ == "__main__":
    # Charger le modèle au démarrage
    load_model()

    # Démarrer l'application
    app.run(debug=True, host="0.0.0.0", port=5000)
