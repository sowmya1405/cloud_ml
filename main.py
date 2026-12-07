from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
from sklearn.datasets import load_iris

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model/iris_model.joblib")

# Get Iris flower names
iris = load_iris()
class_names = iris.target_names

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json.get("data", [])

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        input_data = np.array(data)

        # Predict flower class
        prediction = model.predict(input_data)[0]

        # Convert numerical class into flower name
        flower_name = class_names[int(prediction)]

        return jsonify({
            "predictions": [flower_name],
            "class_id": int(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)