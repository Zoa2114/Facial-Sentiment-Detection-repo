import os
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from tensorflow.keras.models import model_from_json # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import InputLayer, Conv2D, MaxPooling2D, Dropout, Flatten, Dense # type: ignore

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Emotion dictionary for displaying the emotion name
emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}

# Load the model from JSON file
with open('model/emotion_model.json', 'r') as json_file:
    loaded_model_json = json_file.read()
emotion_model = model_from_json(loaded_model_json, custom_objects={
    'Sequential': Sequential,
    'Conv2D': Conv2D,
    'MaxPooling2D': MaxPooling2D,
    'Dropout': Dropout,
    'Flatten': Flatten,
    'Dense': Dense,
    'InputLayer': InputLayer
})

# Load the model weights
emotion_model.load_weights("model/emotion_model.h5")
print("Loaded model from disk")

# Load face detector
face_detector = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')

# Function to detect emotions from an image
def detect_emotion_from_image():
    def capture_image():
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            cv2.imshow("Capture Image - Press 'c' to capture or 'q' to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('c'):  # Capture the image when 'c' is pressed
                captured_image = frame
                cap.release()
                cv2.destroyAllWindows()
                process_image(captured_image)
                return
            elif cv2.waitKey(1) & 0xFF == ord('q'):  # Quit without capturing
                cap.release()
                cv2.destroyAllWindows()
                return

    def process_image(image):
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray_image, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi_gray = gray_image[y:y + h, x:x + w]
            cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
            prediction = emotion_model.predict(cropped_img)
            emotion_label = emotion_dict[int(np.argmax(prediction))]
            
            cv2.rectangle(image, (x, y - 50), (x + w, y + h + 10), (0, 255, 0), 4)
            cv2.putText(image, emotion_label, (x + 5, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        
        cv2.imshow("Emotion Detection - Image", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def select_image():
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            image = cv2.imread(file_path)
            process_image(image)

    # Prompt user to capture or select an image
    response = messagebox.askyesno("Image Capture", "Do you want to capture an image using your webcam?")
    if response:  # User chooses to capture an image
        capture_image()
    else:  # User chooses to select an image
        select_image()

# Function to detect emotions from a video
def detect_emotion_from_video():
    file_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4;*.avi;*.mov")])
    if not file_path:
        return
    
    cap = cv2.VideoCapture(file_path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            roi_gray = gray_frame[y:y + h, x:x + w]
            cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
            prediction = emotion_model.predict(cropped_img)
            emotion_label = emotion_dict[int(np.argmax(prediction))]
            
            cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (0, 255, 0), 4)
            cv2.putText(frame, emotion_label, (x + 5, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        
        cv2.imshow("Emotion Detection - Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# Function to detect emotions using webcam
def start_emotion_detection():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            roi_gray = gray_frame[y:y + h, x:x + w]
            cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
            prediction = emotion_model.predict(cropped_img)
            emotion_label = emotion_dict[int(np.argmax(prediction))]
            
            cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (0, 255, 0), 4)
            cv2.putText(frame, emotion_label, (x + 5, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        
        cv2.imshow("Emotion Detection - Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# Function to close the application
def exit_app():
    root.quit()

# Set up the Tkinter GUI
root = tk.Tk()
root.title("Emotion Detection")
root.geometry("600x400")
root.configure(bg="#282c34")

header_label = tk.Label(root, text="Welcome to Emotion Detection", bg="#61afef", fg="white", font=("Helvetica", 16, "bold"), pady=10)
header_label.pack(fill=tk.X, pady=(10, 20))

start_button = tk.Button(root, text="Start Webcam Detection", command=start_emotion_detection, height=2, width=25, bg="#98c379", fg="black", font=("Helvetica", 12, "bold"))
start_button.pack(pady=10)

image_button = tk.Button(root, text="Capture/Select Image", command=detect_emotion_from_image, height=2, width=25, bg="#61afef", fg="white", font=("Helvetica", 12, "bold"))
image_button.pack(pady=10)

video_button = tk.Button(root, text="Select Video for emotion detection", command=detect_emotion_from_video, height=2, width=25, bg="#d19a66", fg="white", font=("Helvetica", 12, "bold"))
video_button.pack(pady=10)

exit_button = tk.Button(root, text="Exit", command=exit_app, height=2, width=25, bg="#e06c75", fg="white", font=("Helvetica", 12, "bold"))
exit_button.pack(pady=10)

footer_label = tk.Label(root, text="Press 'q' to quit detection once started.", bg="#282c34", fg="#abb2bf", font=("Helvetica", 10))
footer_label.pack(side=tk.BOTTOM, pady=10)

root.mainloop()
