"""
CardioIA — Fase 4 | Backend Flask + Interface Web + API REST para App Mobile (React Native)

Endpoints:
  GET  /             -> Interface Web interativa do Assistente Cardiológico Virtual
  GET  /api/health   -> Status da API e do modelo carregado
  POST /api/predict  -> Recebe imagem (multipart/form-data campo 'image' ou JSON base64 'image_base64')
                        e retorna classificação (Cardiomegalia vs Normal), probabilidade e recomendações.
"""

from __future__ import annotations

import base64
import io
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("CARDIOIA_MODEL_PATH", BASE_DIR / "models" / "cardioia_model.keras"))
IMG_SIZE = (224, 224)
THRESHOLD = float(os.environ.get("CARDIOIA_THRESHOLD", "0.50"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
CORS(app)

# Carregamento opcional do modelo Keras treinado na Parte 2
keras_model = None
INFERENCE_MODE = "demo_heuristic"
MODEL_NAME = "Heurística Radiográfica Simulada (coloque cardioia_model.keras em backend/models/)"

if MODEL_PATH.exists():
    try:
        import tensorflow as tf

        keras_model = tf.keras.models.load_model(MODEL_PATH)
        INFERENCE_MODE = "keras_cnn"
        MODEL_NAME = keras_model.name or MODEL_PATH.name
        print(f"[CardioIA] Modelo Keras carregado com sucesso: {MODEL_PATH}")
    except Exception as exc:
        print(f"[CardioIA] Aviso: falha ao carregar {MODEL_PATH} ({exc}). Usando modo demo.")
else:
    print(f"[CardioIA] Modelo não encontrado em {MODEL_PATH}. Executando em modo demo_heuristic.")


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """Replica o pipeline da Parte 1: Grayscale -> CLAHE -> Resize 224x224 -> RGB."""
    gray = np.array(pil_img.convert("L"), dtype=np.uint8)

    if cv2 is not None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        resized = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    else:
        resized = np.array(Image.fromarray(gray).resize(IMG_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
        rgb = np.stack([resized, resized, resized], axis=-1)

    return rgb


def predict_probability(rgb_224: np.ndarray) -> float:
    """Retorna a probabilidade estimada de Cardiomegalia entre 0.0 e 1.0."""
    if keras_model is not None:
        batch = np.expand_dims(rgb_224.astype(np.float32), axis=0)
        pred = keras_model.predict(batch, verbose=0)
        return float(np.clip(pred.ravel()[0], 0.0, 1.0))

    # Modo demonstração determinístico (quando o .keras ainda não foi exportado do Colab):
    # Avalia a razão de intensidade da região central-inferior (silhueta cardíaca) vs campos pulmonares.
    gray = rgb_224[:, :, 0].astype(np.float32) / 255.0
    h, w = gray.shape
    heart_roi = gray[int(h * 0.45) : int(h * 0.78), int(w * 0.36) : int(w * 0.68)]
    lung_roi = gray[int(h * 0.22) : int(h * 0.65), int(w * 0.14) : int(w * 0.34)]
    cardiac_density = float(np.mean(heart_roi))
    lung_density = float(np.mean(lung_roi))
    contrast_ratio = cardiac_density - lung_density
    # Mapeamento suave sigmoidal para probabilidade simulada
    prob = 1.0 / (1.0 + np.exp(-6.5 * (contrast_ratio - 0.28)))
    return float(np.clip(prob, 0.05, 0.95))


def build_clinical_response(prob_cardiomegaly: float) -> dict:
    is_cardiomegaly = prob_cardiomegaly >= THRESHOLD
    predicted_class = "Cardiomegaly" if is_cardiomegaly else "Normal"
    predicted_label_pt = "Cardiomegalia (Alteração Suspeita)" if is_cardiomegaly else "Normal (Sem Achados de Cardiomegalia)"
    confidence = prob_cardiomegaly if is_cardiomegaly else (1.0 - prob_cardiomegaly)

    if prob_cardiomegaly >= 0.75:
        risk_level = "Alto"
        recommendation = (
            "Sinal compatível com aumento da silhueta cardíaca. Recomenda-se avaliação prioritária "
            "por médico cardiologista e correlação com ecocardiograma e histórico clínico."
        )
    elif prob_cardiomegaly >= THRESHOLD:
        risk_level = "Moderado"
        recommendation = (
            "Achado sugestivo de alteração cardíaca em zona intermediária. Recomenda-se revisão "
            "por radiologista/cardiologista e verificação da incidência radiográfica (PA vs AP)."
        )
    else:
        risk_level = "Baixo"
        recommendation = (
            "Não foram identificados sinais evidentes de cardiomegalia na radiografia enviada. "
            "Manter acompanhamento clínico de rotina conforme orientação médica."
        )

    return {
        "predicted_class": predicted_class,
        "predicted_label_pt": predicted_label_pt,
        "is_cardiomegaly": is_cardiomegaly,
        "probability_cardiomegaly": round(prob_cardiomegaly, 4),
        "probability_normal": round(1.0 - prob_cardiomegaly, 4),
        "confidence": round(confidence, 4),
        "confidence_percent": round(confidence * 100, 1),
        "risk_level": risk_level,
        "threshold": THRESHOLD,
        "recommendation": recommendation,
        "inference_mode": INFERENCE_MODE,
        "model_name": MODEL_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "Aviso Ético: Este é um protótipo acadêmico de apoio à decisão clínica (CardioIA - FIAP). "
            "Os resultados NÃO substituem laudo radiológico nem diagnóstico médico profissional."
        ),
    }


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        inference_mode=INFERENCE_MODE,
        model_name=MODEL_NAME,
    )


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "service": "CardioIA Fase 4 API",
            "inference_mode": INFERENCE_MODE,
            "model_name": MODEL_NAME,
            "classes": ["Normal", "Cardiomegaly"],
            "input_size": list(IMG_SIZE),
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    pil_img = None

    if "image" in request.files:
        file = request.files["image"]
        if not file or file.filename == "":
            return jsonify({"error": "Nenhum arquivo de imagem foi enviado."}), 400
        try:
            pil_img = Image.open(file.stream)
        except Exception:
            return jsonify({"error": "Arquivo inválido. Envie uma imagem PNG ou JPG."}), 400
    elif request.is_json and "image_base64" in (request.get_json(silent=True) or {}):
        b64_data = request.get_json()["image_base64"]
        if "," in b64_data:
            b64_data = b64_data.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64_data)
            pil_img = Image.open(io.BytesIO(raw_bytes))
        except Exception:
            return jsonify({"error": "Base64 inválido para imagem."}), 400
    else:
        return jsonify({"error": "Envie uma imagem no campo multipart 'image' ou JSON 'image_base64'."}), 400

    rgb_224 = preprocess_image(pil_img)
    prob = predict_probability(rgb_224)
    return jsonify(build_clinical_response(prob))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
