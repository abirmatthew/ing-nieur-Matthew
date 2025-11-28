"""
Script d'entraînement du modèle de détection du cancer de la peau
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration des chemins
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Paramètres
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 20

# Créer le dossier models s'il n'existe pas
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    """Charge et prépare les données d'entraînement et de test"""
    # Augmentation des données pour l'entraînement
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
        validation_split=0.2,  # Utilisation de 20% des données pour la validation
    )

    # Chargement des données d'entraînement
    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",  # Utilisation du sous-ensemble d'entraînement
    )

    # Chargement des données de validation
    validation_generator = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",  # Utilisation du sous-ensemble de validation
    )

    # Préparation des données de test (sans augmentation)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    test_generator = test_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "test"),
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )

    return train_generator, validation_generator, test_generator


def create_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    """Crée le modèle CNN"""
    model = models.Sequential(
        [
            # Première couche de convolution
            layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            # Deuxième couche de convolution
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            # Troisième couche de convolution
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),
            # Couches entièrement connectées
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ]
    )

    # Compilation du modèle
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    return model


def plot_training_history(history):
    """Affiche les courbes d'apprentissage"""
    # Précision
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Précision (entraînement)")
    plt.plot(history.history["val_accuracy"], label="Précision (validation)")
    plt.title("Précision du modèle")
    plt.ylabel("Précision")
    plt.xlabel("Époque")
    plt.legend()

    # Perte
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Perte (entraînement)")
    plt.plot(history.history["val_loss"], label="Perte (validation)")
    plt.title("Perte du modèle")
    plt.ylabel("Perte")
    plt.xlabel("Époque")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "training_history.png"))
    plt.show()


def evaluate_model(model, test_generator):
    """Évalue le modèle sur l'ensemble de test"""
    # Évaluation du modèle
    print("\nÉvaluation sur l'ensemble de test...")
    test_loss, test_accuracy, test_auc = model.evaluate(test_generator)
    print(f"\nPrécision sur l'ensemble de test: {test_accuracy:.4f}")
    print(f"AUC sur l'ensemble de test: {test_auc:.4f}")

    # Prédictions
    y_pred = (model.predict(test_generator) > 0.5).astype("int32")
    y_true = test_generator.classes

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Bénin", "Malin"],
        yticklabels=["Bénin", "Malin"],
    )
    plt.title("Matrice de confusion")
    plt.ylabel("Vérité terrain")
    plt.xlabel("Prédiction")
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"))
    plt.show()

    # Rapport de classification
    print("\nRapport de classification:")
    print(classification_report(y_true, y_pred, target_names=["Bénin", "Malin"]))


def main():
    print("Chargement des données...")
    train_generator, validation_generator, test_generator = load_data()

    print("\nCréation du modèle...")
    model = create_model()
    model.summary()

    # Callbacks
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "best_model.h5"),
        save_best_only=True,
        monitor="val_accuracy",
        mode="max",
        verbose=1,
    )

    early_stopping_cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    # Entraînement du modèle
    print("\nDébut de l'entraînement...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=[checkpoint_cb, early_stopping_cb],
    )

    # Sauvegarde du modèle final
    model.save(os.path.join(MODEL_DIR, "final_model.h5"))
    print(f"\nModèle sauvegardé dans {os.path.join(MODEL_DIR, 'final_model.h5')}")

    # Visualisation des résultats
    plot_training_history(history)
    evaluate_model(model, test_generator)

    print("\nEntraînement terminé avec succès!")


if __name__ == "__main__":
    main()
