import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # 1 = INFO/WARNING/ERROR, 2 = WARNING/ERROR, 3 = ERROR

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model


# Load train model
emotion_model = load_model('./models/best_emotion_model.keras')
age_race_model = load_model('./models/best_age_race_model.keras')

# 2. Defining
TARGET_SIZE = (128, 128)
EMOTION_LABELS = {0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy', 4: 'Sad', 5: 'Surprise', 6: 'Neutral'}
RACE_LABELS = {0: 'White', 1: 'Black', 2: 'Asian', 3: 'Indian', 4: 'Other'}

# 3. Hàm tiền xử lý ảnh (phải giống hệt trong quá trình training)
def preprocess_face(face_img):
    # Resize về 128x128
    face_img = cv2.resize(face_img, TARGET_SIZE)
    # Chuyển về RGB (nếu cần) và chuẩn hóa
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB) # Tùy thuộc vào đầu vào
    face_img = tf.keras.applications.mobilenet_v2.preprocess_input(face_img)
    # Add batch 
    return np.expand_dims(face_img, axis=0)


# Using open_cv
def run_live_demo():
    # Load bộ phân loại khuôn mặt (ví dụ: Haarcascades)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0) # Mở webcam

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            # face_Crop
            face_crop = frame[y:y+h, x:x+w]
            
            # processed_Face
            processed_face = preprocess_face(face_crop)

            # emo_pred
            emo_preds = emotion_model.predict(processed_face, verbose=0)
            emotion = EMOTION_LABELS[np.argmax(emo_preds[0])]

            # pred age, race
            age_preds, race_preds = age_race_model.predict(processed_face, verbose=0)
            age = int(age_preds[0][0])
            race = RACE_LABELS[np.argmax(race_preds[0])]

            # Draw label name
            label = f"Emotion: {emotion}"
            label_ar = f"Age: {age} | Race: {race}"
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, label, (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, label_ar, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


        cv2.imshow('Live Face Demo', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_live_demo()