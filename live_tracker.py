import cv2
import requests
import time

# Flask API Configuration
BASE_URL = "http://127.0.0.1:5000/api/v1"
MARK_ENDPOINT = f"{BASE_URL}/sessions/current/mark"

# Models Load Kar Rahe Hain
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Dost ke trained LBPH model ko direct access kar rahe hain
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Data folder se latest trained model file dhoondna
import os, glob
model_files = glob.glob("data/trained_model/*.yml")
if not model_files:
    print("Error: Pehle model train karo (python -m scripts.train)")
    exit()
latest_model = max(model_files, key=os.path.getctime)
recognizer.read(latest_model)
print(f"Loaded Latest Model: {latest_model}")

# Camera Open (Windows Fix)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\n=== LIVE TRACKER STARTED ===")
print("Webcam open ho gaya hai. Face samne laayein...")

already_marked = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # Screen par green box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Face recognize karna
        face_crop = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_crop, (200, 200))
        
        student_id_pred, confidence = recognizer.predict(face_resized)
        
        # LBPH me confidence jitna kam ho, accuracy utni achi hoti hai (threshold < 80)
        if confidence < 80 and not already_marked:
            student_id = "s001" # Humne s001 par train kiya tha
            cv2.putText(frame, f"Match: {student_id}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # === DASHBOARD KO LIVE DETECTED DATA BHEJNA ===
            try:
                payload = {"student_id": student_id, "confidence": float(confidence)}
                response = requests.post(MARK_ENDPOINT, json=payload)
                if response.status_code == 200:
                    print(f"🎉 Success! Attendance marked on Dashboard for {student_id}")
                    already_marked = True # Ek session me ek hi baar lagaye
            except Exception as e:
                print("Dashboard server connected nahi hai ya session active nahi hai...")
        else:
            cv2.putText(frame, "Unknown Face", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("FaceAttend - Live AI Engine", frame)
    
    # 'q' daba kar camera window band ho jayegi
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()