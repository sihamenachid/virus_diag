from pipeline.virus_model_builder import VirusModelBuilder

# Nouveau patient : [ecart_temperature (°C au-dessus de 37), fievre, toux, fatigue]
# ex : 39.2 °C -> 2.2
patient = [2.2, 1, 1, 0]

for model_type in ["LogisticRegression", "NeuralNetwork", "SVM"]:
    print(f"\n=== {model_type} ===")

    system = (
        VirusModelBuilder()
        .load_data("data/patient_data.csv")
        .split_data(test_ratio=0.2)
        .choose_model(model_type, n_features=4)
        .train_model(verbose=True)
        .evaluate_model()
        .build()
    )

    scores = system.get_metrics()
    print("   " + " | ".join(f"{k} = {v:.2f}" for k, v in scores.items()))
    print(f"   Diagnostic du patient {patient} : {system.diagnose(patient)}")
