from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the KNN model and the Scaler saved from your notebook
model = pickle.load(open('knn_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Mapping dictionary for the predicted labels
item_map = {0: 'Bread', 1: 'Cake', 2: 'Cookies', 3: 'ColdCoffee'}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get values from the form
    features = [float(x) for x in request.form.values()]
    final_features = [np.array(features)]
    
    # Scale features as done in the notebook
    scaled_features = scaler.transform(final_features)
    
    # Predict
    prediction = model.predict(scaled_features)
    output = item_map.get(prediction[0], "Unknown")

    return render_template('index.html', prediction_text=f'Predicted Top Selling Item: {output}')

if __name__ == "__main__":
    app.run(debug=True)