import os
import cv2
import numpy as np
from tqdm import tqdm


class DataPreprocessor:
    def __init__(self, input_dir, output_dir, img_size=(224, 224)):
        """
        Initialise le prétraitement des données
        
        Args:
            input_dir (str): Répertoire racine contenant les données brutes
            output_dir (str): Répertoire de sortie pour les données prétraitées
            img_size (tuple): Dimensions de sortie des images (hauteur, largeur)
        """
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.img_size = img_size

        # Créer les dossiers de sortie s'ils n'existent pas
        self.train_dir = os.path.join(output_dir, "train")
        self.val_dir = os.path.join(output_dir, "val")
        self.test_dir = os.path.join(output_dir, "test")

        for directory in [self.train_dir, self.val_dir, self.test_dir]:
            for class_name in ["benign", "malignant"]:
                os.makedirs(os.path.join(directory, class_name), exist_ok=True)

    def preprocess_image(self, image_path):
        """
        Prétraite une seule image
        
        Args:
            image_path (str): Chemin vers l'image à prétraiter
            
        Returns:
            numpy.ndarray: Image prétraitée
        """
        # Charger l'image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Erreur lors du chargement de l'image: {image_path}")
            return None

        # Convertir en niveaux de gris si nécessaire
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Redimensionner l'image
        img = cv2.resize(img, (self.img_size[1], self.img_size[0]))

        # Normaliser les valeurs des pixels entre 0 et 1
        img = img.astype("float32") / 255.0

        # Ajouter une dimension de canal si nécessaire
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=-1)

        return img

    def process_dataset(self, split_ratio=(0.7, 0.15, 0.15)):
        """
        Prétraite toutes les images et les divise en ensembles d'entraînement, de validation et de test
        
        Args:
            split_ratio (tuple): Ratio de division (train, val, test)
        """
        # Vérifier que la somme des ratios est égale à 1
        assert (
            abs(sum(split_ratio) - 1.0) < 1e-6
        ), "La somme des ratios doit être égale à 1"

        # Parcourir les classes (bénin/malin)
        for class_name in ["benign", "malignant"]:
            class_dir = os.path.join(self.input_dir, class_name)

            # Vérifier si le dossier de la classe existe
            if not os.path.exists(class_dir):
                print(f"Avertissement: Le dossier {class_dir} n'existe pas. Ignoré.")
                continue

            # Lister toutes les images
            image_files = [
                f
                for f in os.listdir(class_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
            ]

            # Mélanger les fichiers de manière aléatoire
            np.random.shuffle(image_files)

            # Calculer les indices de séparation
            n_total = len(image_files)
            train_end = int(n_total * split_ratio[0])
            val_end = train_end + int(n_total * split_ratio[1])

            # Diviser les fichiers
            train_files = image_files[:train_end]
            val_files = image_files[train_end:val_end]
            test_files = image_files[val_end:]

            # Traiter chaque ensemble
            self._process_file_set(train_files, class_name, self.train_dir)
            self._process_file_set(val_files, class_name, self.val_dir)
            self._process_file_set(test_files, class_name, self.test_dir)

    def _process_file_set(self, file_list, class_name, output_dir):
        """
        Traite un ensemble de fichiers et les enregistre dans le répertoire de sortie
        """
        output_class_dir = os.path.join(output_dir, class_name)

        for filename in tqdm(
            file_list, desc=f"Traitement {os.path.basename(output_dir)} - {class_name}"
        ):
            input_path = os.path.join(self.input_dir, class_name, filename)
            output_path = os.path.join(output_class_dir, filename)

            # Prétraiter l'image
            processed_img = self.preprocess_image(input_path)

            if processed_img is not None:
                # Enregistrer l'image prétraitée
                cv2.imwrite(output_path, (processed_img * 255).astype("uint8"))


if __name__ == "__main__":
    # Exemple d'utilisation
    input_directory = "data/raw"  # À adapter selon votre structure
    output_directory = "data/processed"

    preprocessor = DataPreprocessor(
        input_dir=input_directory, output_dir=output_directory
    )
    preprocessor.process_dataset()
