import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import pandas as pd
from datetime import datetime
import os

MODEL_PATH = 'model\mobilenetv2_kidney_tumor.h5'
model = load_model(MODEL_PATH)

def predict_kidney_disease(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)[0][0]
    label = "Kidney Disease" if prediction > 0.5 else "Normal"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    return label, float(confidence)



def save_prediction(name, result, confidence):
    record = pd.DataFrame([{
        'Image': name,
        'Prediction': result,
        'Confidence': f"{confidence:.2f}",
        'Time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])

    if os.path.exists('history.csv') and os.path.getsize('history.csv') > 0:
        try:
            history = pd.read_csv('history.csv')
            history = pd.concat([record, history], ignore_index=True)
        except Exception as e:
            print("Error reading history.csv:", e)
            history = record
    else:
        history = record

    history.to_csv('history.csv', index=False)

def load_history():
    if os.path.exists('history.csv') and os.path.getsize('history.csv') > 0:
        try:
            return pd.read_csv('history.csv')
        except Exception as e:
            print("Error loading history:", e)
            return pd.DataFrame(columns=["Image", "Prediction", "Confidence", "Time"])
    else:
        return pd.DataFrame(columns=["Image", "Prediction", "Confidence", "Time"])
