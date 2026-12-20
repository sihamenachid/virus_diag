"""
Chapitre 9 : Design Pattern Builder appliqué au projet virus_diag.

Remplace la construction procédurale qui était directement dans
main.py (chargement données + choix du modèle + entraînement +
évaluation + prédicteur, tout mélangé en ligne) par une construction
étape par étape, lisible et testable séparément.
"""

from core.dataset import Dataset
from core.optimizer import GradientDescent
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.svm import SVM
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator
from pipeline.virus_diagnosis_system import VirusDiagnosisSystem
from app.interface_clinique import ClinicalPredictor


class VirusModelBuilder:
    """Construit un VirusDiagnosisSystem étape par étape (fluent interface)."""

    # Fabrique de modèles + hyperparamètres par défaut (repris de main.py)
    _MODEL_FACTORIES = {
        "LogisticRegression": lambda n_features: LogisticRegression(n_features=n_features),
        "NeuralNetwork": lambda n_features: NeuralNetwork(n_features=n_features, n_hidden=4),
        "SVM": lambda n_features: SVM(n_features=n_features),
    }
    _DEFAULT_PARAMS = {
        "LogisticRegression": (0.5, 200),
        "NeuralNetwork": (0.05, 100),
        "SVM": (0.1, 200),
    }

    def __init__(self):
        self.dataset = None
        self.X_train = self.X_test = None
        self.y_train = self.y_test = None
        self.model = None
        self.optimizer = None
        self.epochs = None
        self.metrics = {}

    def load_data(self, path):
        self.dataset = Dataset(path)
        return self

    def split_data(self, test_ratio=0.2, seed=42):
        self.X_train, self.X_test, self.y_train, self.y_test = self.dataset.split(
            test_ratio=test_ratio, seed=seed
        )
        return self

    def choose_model(self, model_type, n_features=4):
        """Sélectionne et instancie le modèle (sans if/elif dans main.py)."""
        if model_type not in self._MODEL_FACTORIES:
            raise ValueError(f"Modèle inconnu : {model_type}")
        self.model = self._MODEL_FACTORIES[model_type](n_features)
        lr, self.epochs = self._DEFAULT_PARAMS[model_type]
        self.optimizer = GradientDescent(lr)
        return self

    def train_model(self, verbose=False):
        Trainer(self.model, self.optimizer, self.epochs).fit(
            self.X_train, self.y_train, verbose=verbose
        )
        return self

    def evaluate_model(self):
        self.metrics = Evaluator(self.model).evaluate(self.X_test, self.y_test)
        return self

    def build(self) -> VirusDiagnosisSystem:
        predictor = ClinicalPredictor(self.model)
        return VirusDiagnosisSystem(predictor, self.metrics)
