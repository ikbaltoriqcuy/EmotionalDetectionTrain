import cv2
import numpy as np

# ================================
# LOAD TFLITE MODEL
# ================================
try:
    from ai_edge_litert.interpreter import Interpreter
    interpreter = Interpreter(model_path="fer_model.tflite")
except ImportError:
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path="fer_model.tflite")

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Label emosi (FER2013)
emotion_labels = [
    "Angry", "Disgust", "Fear",
    "Happy", "Sad", "Surprise"
]

# ================================
# FACE DETECTOR (HAAR CASCADE)
# ================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ================================
# START CAMERA
# ================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("\n[ERROR] Kamera tidak bisa diakses.")
    print("Fix di macOS:")
    print("  1. Buka System Settings > Privacy & Security > Camera")
    print("  2. Aktifkan akses untuk PyCharm atau Terminal yang kamu pakai")
    print("  3. Restart aplikasi lalu jalankan ulang script ini\n")
    exit(1)

print("Kamera aktif. Tekan ESC untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Gagal membaca frame dari kamera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        # Resize ke 48x48
        face = cv2.resize(face, (48, 48))

        # Normalisasi
        face = face / 255.0

        # Reshape sesuai model
        face = np.reshape(face, (1, 48, 48, 1)).astype(np.float32)

        # ================================
        # PREDIKSI TFLITE
        # ================================
        interpreter.set_tensor(input_details[0]['index'], face)
        interpreter.invoke()
        preds = interpreter.get_tensor(output_details[0]['index'])

        emotion = emotion_labels[np.argmax(preds)]
        confidence = float(np.max(preds)) * 100

        # ================================
        # DISPLAY
        # ================================
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{emotion} ({confidence:.1f}%)",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("TFLite Emotion Detection", frame)

    # tekan ESC untuk keluar
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
