import cv2
import numpy as np
import time
import requests
from flask import Flask, render_template, Response
import os

# Tenter d'importer face_recognition (optionnel)
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("⚠️  face_recognition non disponible. Reconnaissance faciale désactivée.")

# ==============================
# CONFIG TELEGRAM
# ==============================
TOKEN = "7830595656:AAFk3HqrodqVSBP8CGsSkAWCUcGFzdZot_I"
CHAT_ID = "7187367236"

def send_telegram_photo(image_path):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        requests.post(url, data={"chat_id": CHAT_ID}, files={"photo": photo})

# ==============================
# CHARGEMENT VISAGE CONNU
# ==============================
known_encodings = []
known_names = []

if FACE_RECOGNITION_AVAILABLE:
    for file in os.listdir("known_faces"):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            try:
                image = face_recognition.load_image_file(f"known_faces/{file}")
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    encoding = encodings[0]
                    known_encodings.append(encoding)
                    known_names.append(file.split('.')[0])
                else:
                    print(f"Aucun visage trouvé dans {file}")
            except Exception as e:
                print(f"Erreur lors du chargement de {file}: {e}")
else:
    print("Reconnaissance faciale désactivée - utilisation mode mouvement uniquement")

# ==============================
# CAMERA
# ==============================
cap = cv2.VideoCapture(0)
CAMERA_AVAILABLE = False

if cap.isOpened():
    ret, frame1 = cap.read()
    if ret:
        ret, frame2 = cap.read()
        if ret:
            CAMERA_AVAILABLE = True
            print("✅ Caméra détectée et fonctionnelle")
    
    if not CAMERA_AVAILABLE:
        print("⚠️  Caméra détectée mais pas de frame. Mode simulation activé.")
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        frame2 = np.zeros((480, 640, 3), dtype=np.uint8)
else:
    print("⚠️  Aucune caméra trouvée. Mode simulation activé.")
    frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
    frame2 = np.zeros((480, 640, 3), dtype=np.uint8)

last_capture_time = 0

# ==============================
# FLASK APP
# ==============================
app = Flask(__name__)

def generate_frames():
    global frame1, frame2, last_capture_time

    while True:
        try:
            # Si caméra disponible, lire la frame
            if CAMERA_AVAILABLE:
                ret, frame2 = cap.read()
                if not ret:
                    print("Erreur de lecture caméra, réinitialisation...")
                    frame1 = frame2  # Garder la dernière frame valide
            
            diff = cv2.absdiff(frame1, frame2)
            gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
            dilated = cv2.dilate(thresh, None, iterations=3)

            contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            motion_detected = False

            for contour in contours:
                if cv2.contourArea(contour) < 1000:
                    continue

                motion_detected = True
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame1, (x, y), (x+w, y+h), (0,255,0), 2)

            # ==============================
            # RECONNAISSANCE FACIALE
            # ==============================
            if FACE_RECOGNITION_AVAILABLE and known_encodings and CAMERA_AVAILABLE:
                rgb = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
                faces = face_recognition.face_locations(rgb)
                encodings = face_recognition.face_encodings(rgb, faces)

                for (top, right, bottom, left), face_encoding in zip(faces, encodings):
                    matches = face_recognition.compare_faces(known_encodings, face_encoding)
                    name = "INCONNU"

                    if True in matches:
                        match_index = matches.index(True)
                        name = known_names[match_index]

                    color = (0,255,0) if name != "INCONNU" else (0,0,255)

                    cv2.rectangle(frame1, (left, top), (right, bottom), color, 2)
                    cv2.putText(frame1, name, (left, top-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Ajouter texte de mode simulation si pas de caméra
            if not CAMERA_AVAILABLE:
                cv2.putText(frame1, "MODE SIMULATION", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # ==============================
            # CAPTURE + TELEGRAM
            # ==============================
            if motion_detected and (time.time() - last_capture_time > 5) and CAMERA_AVAILABLE:
                filename = f"capture_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame1)

                try:
                    send_telegram_photo(filename)
                    print("📤 Envoyé Telegram")
                except Exception as e:
                    print(f"❌ Erreur Telegram: {e}")

                last_capture_time = time.time()

            # ==============================
            # STREAM WEB
            # ==============================
            _, buffer = cv2.imencode('.jpg', frame1)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

            frame1 = frame2
        
        except Exception as e:
            print(f"Erreur dans generate_frames: {e}")
            time.sleep(0.1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 Serveur de surveillance démarrage...")
    print("=" * 50)
    print("✅ Face Recognition:", "Activée" if FACE_RECOGNITION_AVAILABLE else "Désactivée")
    print("✅ Caméra:", "Connectée" if CAMERA_AVAILABLE else "Mode simulation")
    print("✅ Nombre de visages connus:", len(known_names))
    print("=" * 50)
    print("📍 Accédez à l'interface: http://localhost:5000")
    print("=" * 50)
    app.run(host='0.0.0.0', port=5000, debug=False)
