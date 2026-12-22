"""Flask REST API."""


def create_app(predictor):
    from flask import Flask, jsonify, request

    app = Flask(__name__)

    @app.route("/predict", methods=["POST"])
    def predict_endpoint():
        data = request.get_json(silent=True) or {}
        raw_text = str(data.get("ticket", "")).strip()
        if not raw_text:
            return jsonify({"error": "No ticket text provided"}), 400
        return jsonify(predictor.predict(raw_text))

    return app
