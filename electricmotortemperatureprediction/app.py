from flask import Flask, render_template, request
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        input_data = np.array([features])
        prediction = model.predict(input_data)[0]
        return render_template('index.html', prediction_text=f'Predicted Temperature: {prediction:.2f} °C')
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
