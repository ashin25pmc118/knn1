from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Professional model loading with error handling
def load_model_files():
    try:
        model = pickle.load(open('knn_model.pkl', 'rb'))
        scaler = pickle.load(open('scaler.pkl', 'rb'))
        return model, scaler
    except FileNotFoundError:
        print("Error: model.pkl or scaler.pkl not found.")
        return None, None

model, scaler = load_model_files()

# Item mapping from your dataset
item_map = {0: 'Bread', 1: 'Cake', 2: 'Cookies', 3: 'ColdCoffee'}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return render_template('index.html', prediction_text="Error: Model files missing.")

    try:
        # Extract features in the order of your CSV
        # order: sugar_g, butter_g, flour_g, weight_g, price_rs, sweetness, crunch
        features = [float(request.form[f]) for f in [
            'sugar', 'butter', 'flour', 'weight', 'price', 'sweetness', 'crunch'
        ]]
        
        final_features = np.array([features])
        scaled_features = scaler.transform(final_features)
        
        prediction = model.predict(scaled_features)
        output = item_map.get(prediction[0], "Unknown Product")

        return render_template('index.html', 
                               prediction_text=f'Predicted Product: {output}',
                               original_input=features)
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error processing input: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)