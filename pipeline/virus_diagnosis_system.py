class VirusDiagnosisSystem:
    """
    Objet final construit par VirusModelBuilder : un système de
    diagnostic complet, prêt à l'emploi pour un médecin, qui encapsule
    le modèle entraîné, son prédicteur clinique et ses métriques.
    """

    def __init__(self, predictor, metrics):
        self.predictor = predictor
        self.metrics = metrics

    def diagnose(self, patient_data):
        """Renvoie 'Infecté' ou 'Sain' pour un nouveau patient."""
        return self.predictor.diagnose(patient_data)

    def get_metrics(self):
        return self.metrics
