import joblib
import os
import numpy as np

# Đường dẫn tới file model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models_da1", "svm_model.pkl")

# Load model
model = joblib.load(MODEL_PATH)

# Thông tin loài hoa
FLOWER_INFO = {
    "setosa": {
        "img": "/static/setosa.jpg",
        "desc": "Iris Setosa là loài hoa nhỏ nhắn, thường mọc ở vùng khí hậu lạnh. Đặc trưng bởi những cánh hoa nhỏ, màu tím nhạt hoặc xanh dương."
    },
    "versicolor": {
        "img": "/static/versicolor.jpg",
        "desc": "Iris Versicolor (Blue Flag) có nguồn gốc từ Bắc Mỹ. Loài hoa này nổi bật với sự pha trộn độc đáo giữa màu xanh lam và tím trên cánh hoa."
    },
    "virginica": {
        "img": "/static/virginica.jpg",
        "desc": "Iris Virginica là loài hoa lớn, phát triển mạnh mẽ ở vùng đất ngập nước. Cánh hoa rộng, màu tím đậm mang vẻ đẹp kiêu sa và quyến rũ."
    }
}

def predict(data):
    features = np.array([[data['sepal_length'], data['sepal_width'], data['petal_length'], data['petal_width']]])
    prediction_id = int(model.predict(features)[0])
    species_dict = {0: "setosa", 1: "versicolor", 2: "virginica"}
    species_name = species_dict[prediction_id]
    
    return {
        "prediction_id": prediction_id,
        "species": species_name,
        "flower_info": FLOWER_INFO[species_name]
    }