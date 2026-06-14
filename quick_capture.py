import cv2
import os
import time

student_id = "s001"
output_dir = f"data/raw_faces/{student_id}"
os.makedirs(output_dir, exist_ok=True)

# Haar Cascade Face Detector model load kar rahe hain (Default OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

print("Direct Windows Camera Test...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Camera ki settings thodi optimize kar rahe hain taake load na pare
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

saved_count = 0
target_count = 30

print("Camera open ho raha hai... Screen par window aayegi, samne dekhein!")
time.sleep(1)

while saved_count < target_count:
    ret, frame = cap.read()
    if not ret:
        print("Frame read nahi ho pa raha...")
        break

    # Ek copy display ke liye aur ek face detect karne ke liye gray image
    display_frame = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Faces detect karna
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # Screen par rectangle dikhana
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Crop aur resize karna (Dost ke model ke mutabiq 200x200 grayscale)
        face_crop = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_crop, (200, 200))
        
        # Image save karna
        img_path = f"{output_dir}/{student_id}_{saved_count:03d}.png"
        cv2.imwrite(img_path, face_resized)
        
        saved_count += 1
        print(f"Captured {saved_count}/{target_count} images.")
        time.sleep(0.1) # Thoda gap taake alag poses capture hon

        if saved_count >= target_count:
            break

    # Window par live show karna (Yeh zaroor khulegi ab)
    cv2.imshow("Face Capture Enrolment - Press 'q' to Quit", display_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Done! {saved_count} images successfully saved in {output_dir}")