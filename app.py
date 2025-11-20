from flask import Flask, render_template, Response, request, jsonify, redirect, url_for, send_from_directory
import cv2
import os
import base64
import numpy as np
import pyttsx3
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import torchvision.transforms as T
from text_recognition import extract_and_speak_text  # Assurez-vous que cette fonction fait bien l'extraction de texte et TTS
import pandas as pd
from dotenv import load_dotenv
from dotenv import load_dotenv
import together
import traceback


app = Flask(__name__)

# Fonction pour enregistrer les suggestions dans un fichier Excel
# Fonction pour enregistrer les suggestions dans un fichier Excel
def save_suggestion_to_excel(name, suggestion):
    file_path = "suggestions.xlsx"

    # Vérifier si le fichier Excel existe déjà
    if os.path.exists(file_path):
        # Si le fichier existe, on charge les données existantes
        df = pd.read_excel(file_path)
    else:
        # Si le fichier n'existe pas, on crée un nouveau DataFrame avec les colonnes 'Nom' et 'Suggestion'
        df = pd.DataFrame(columns=['Nom', 'Suggestion'])

    # Ajouter la nouvelle suggestion dans le DataFrame
    new_row = pd.DataFrame({'Nom': [name], 'Suggestion': [suggestion]})
    df = pd.concat([df, new_row], ignore_index=True)

    # Sauvegarder le DataFrame dans le fichier Excel
    df.to_excel(file_path, index=False, engine='openpyxl')

@app.route('/submit_suggestion', methods=['POST'])
def submit_suggestion():
    name = request.form.get('name')
    suggestion = request.form.get('suggestion')

    if not name or not suggestion:
        return jsonify({"error": "Veuillez remplir tous les champs."})

    # Enregistrer dans un fichier Excel
    save_suggestion_to_excel(name, suggestion)

    return jsonify({"success": "Votre suggestion a été enregistrée avec succès !"})

load_dotenv()

# Configuration du dossier pour télécharger les fichiers
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Historique des fichiers téléchargés
historique_fichiers = []

# Configuration de la caméra
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERREUR] Impossible d'accéder à la caméra.")
    cap = None

# Initialisation du moteur TTS
engine = pyttsx3.init()

# Charger Faster R-CNN pour la détection d'objets
model = fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()
transform = T.Compose([T.ToTensor()])

# Liste des classes d'objets du modèle Faster R-CNN (COCO dataset)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'n/a', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'n/a', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase',
    'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
    'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
    'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# Fonction de génération des images pour le flux vidéo
def generate_frames():
    if cap is None:
        return  # Si la caméra ne fonctionne pas, ne pas continuer
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Extraction du texte et lecture à haute voix
        extract_and_speak_text(frame)  # Lecture du texte détecté en temps réel

        # Détection d'objets et lecture à haute voix
        detected_objects = detect_objects_in_frame(frame)
        for obj in detected_objects:
            speak_text(obj)  # Lire chaque objet détecté à haute voix

        # Conversion du frame en format JPEG pour le flux vidéo
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')


# Routes Flask
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/camera')
def camera():
    return render_template('camera.html')


@app.route('/video_feed')
def video_feed():
    if cap is None:
        return "[ERREUR] Caméra non accessible"
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/settings')
def settings():
    return render_template('settings.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/aide')
def aide():
    return render_template('aide.html')


@app.route('/historique')
def historique():
    fichiers_disponibles = os.listdir(app.config["UPLOAD_FOLDER"])
    return render_template('historique.html', fichiers=fichiers_disponibles)


@app.route('/upload', methods=['POST'])
def upload_file():
    if "file" not in request.files:
        print("[ERREUR] Aucun fichier sélectionné.")
        return redirect(request.url)

    file = request.files["file"]
    if file.filename == "":
        print("[ERREUR] Nom de fichier vide.")
        return redirect(request.url)

    # Vérification si le fichier est une image
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        print("[ERREUR] Format de fichier non valide.")
        return redirect(request.url)

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)
    historique_fichiers.append(file.filename)
    print(f"[INFO] Fichier enregistré : {file.filename} dans {file_path}")
    return redirect(url_for('historique'))


@app.route("/detect_text", methods=["POST"])
def detect_text():
    data = request.get_json()
    image_data = data["image"].split(",")[1]
    image_bytes = base64.b64decode(image_data)
    image_np = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
    text = extract_and_speak_text(image)  # Lecture du texte extrait à haute voix
    return jsonify({"text": text})


@app.route("/detect_objects", methods=["POST"])
def detect_objects():
    data = request.get_json()
    image_data = data["image"].split(",")[1]
    image_bytes = base64.b64decode(image_data)
    image_np = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

    detected_objects = detect_objects_in_frame(image)
    objects = [obj for obj in detected_objects]
    return jsonify({"objects": objects})


# Fonction pour la détection d'objets avec Faster R-CNN
def detect_objects_in_frame(frame):
    frame_tensor = transform(frame).unsqueeze(0)  # Transformer l'image en tensor
    with torch.no_grad():
        prediction = model(frame_tensor)
    labels = prediction[0]['labels']
    scores = prediction[0]['scores']
    objects = []
    for idx, score in enumerate(scores):
        if score > 0.5:  # Seulement les objets avec une probabilité > 50%
            label_idx = labels[idx].item()
            object_name = COCO_CLASSES[label_idx]  # Obtenir le nom de l'objet détecté
            objects.append(object_name)
    return objects


def speak_text(text):
    """Fonction pour parler un texte à haute voix."""
    engine.say(text)  # Utiliser pyttsx3 pour dire le texte
    engine.runAndWait()  # Attendre la fin de la lecture


# Route pour effacer l'historique des fichiers téléchargés
@app.route('/effacer_historique', methods=['POST'])
def effacer_historique():
    files = os.listdir(app.config["UPLOAD_FOLDER"])
    for file in files:
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file)
        if os.path.isfile(file_path):
            os.remove(file_path)  # Supprimer le fichier
    print("[INFO] Historique effacé.")
    return redirect(url_for('historique'))  # Rediriger vers l'historique après suppression

# Charger la clé API
load_dotenv()
together.api_key = os.getenv("TOGETHER_API_KEY")
if not together.api_key:
    print("❌ Clé API TogetherAI manquante ! Vérifie ton fichier .env")

# Dossier pour les fichiers uploadés (chatbot)
UPLOAD_CHATBOT_FOLDER = "uploads"
os.makedirs(UPLOAD_CHATBOT_FOLDER, exist_ok=True)

@app.route('/test')
def test():
    return render_template('test.html')  # Assure-toi d'avoir un fichier test.html

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message", "")
    if not user_message:
        return jsonify({"error": "Le message est vide"}), 400

    try:
        response = together.Complete.create(
            model="mistralai/Mistral-7B-Instruct-v0.1",
            prompt=user_message,
            max_tokens=150,
            temperature=0.7
        )
        if "choices" in response and len(response["choices"]) > 0:
            bot_response = response["choices"][0]["text"].strip()
        else:
            bot_response = "Désolé, je n'ai pas compris."
        return jsonify({"response": bot_response})
    except Exception as e:
        print("❌ Erreur API TogetherAI :", str(e))
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/upload_chat", methods=["POST"])
def upload_file_chat():
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier reçu"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Aucun fichier sélectionné"}), 400
    file_path = os.path.join(UPLOAD_CHATBOT_FOLDER, file.filename)
    file.save(file_path)
    return jsonify({"message": "Fichier reçu !", "url": f"/uploads/{file.filename}"})

@app.route("/uploads/<filename>")
def get_file(filename):
    return send_from_directory(UPLOAD_CHATBOT_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)
