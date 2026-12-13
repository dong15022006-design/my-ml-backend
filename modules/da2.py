import joblib
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models_da2", "breast_cancer_svm.joblib")

model = joblib.load(MODEL_PATH)

def predict(data):
    features = np.array([[
        data['mean_radius'], data['mean_texture'], data['mean_perimeter'], data['mean_area'],
        data['mean_smoothness'], data['mean_compactness'], data['mean_concavity'], data['mean_concave_points'],
        data['mean_symmetry'], data['mean_fractal_dimension'], data['radius_error'], data['texture_error'],
        data['perimeter_error'], data['area_error'], data['smoothness_error'], data['compactness_error'],
        data['concavity_error'], data['concave_points_error'], data['symmetry_error'], data['fractal_dimension_error'],
        data['worst_radius'], data['worst_texture'], data['worst_perimeter'], data['worst_area'],
        data['worst_smoothness'], data['worst_compactness'], data['worst_concavity'], data['worst_concave_points'],
        data['worst_symmetry'], data['worst_fractal_dimension']
    ]])
    prediction = int(model.predict(features)[0])
    result_text = "Benign (Lành tính)" if prediction == 1 else "Malignant (Ác tính)"
    
    return {
        "prediction": prediction,
        "result": result_text
    }