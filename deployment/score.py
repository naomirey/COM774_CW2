
import json
import os
import joblib
import pandas as pd

def init():
    global model_pipeline, threshold

    model_dir = os.environ.get("AZUREML_MODEL_DIR")
    model_path = os.path.join(model_dir, "cicd_failure_model.joblib")

    artifact = joblib.load(model_path)

    model_pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]


def run(raw_data):
    try:
        data = json.loads(raw_data)
        input_data = pd.DataFrame(data["data"])

        probabilities = model_pipeline.predict_proba(input_data)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        results = []
        for prediction, probability in zip(predictions, probabilities):
            results.append({
                "prediction": int(prediction),
                "failure_probability": float(probability),
                "threshold": float(threshold)
            })

        return {"predictions": results}

    except Exception as error:
        return {"error": str(error)}
