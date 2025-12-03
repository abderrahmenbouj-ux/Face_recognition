import threading
import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

reference = cv2.imread("ref.jpeg")
if reference is None:
    raise FileNotFoundError("Reference image not found!")
reference_rgb = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)

match = False
frame_count = 0
lock = threading.Lock()  # Lock for thread safety

def check_face(frame_rgb):
    global match
    try:
        result = DeepFace.verify(
            frame_rgb,
            reference_rgb,
            model_name="VGG-Face",  # Try a different model
            detector_backend="opencv",
            enforce_detection=True  # Enable face detection
        )
        with lock:
            match = result["verified"]
        print(f"Verification result: {result}")  # Debugging output
    except Exception as e:
        print(f"Error during face verification: {e}")  # Debugging output
        with lock:
            match = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Check every 30 frames (~1 second)
    if frame_count % 30 == 0:
        small = cv2.resize(frame_rgb, (320, 240))  # Reduce size
        threading.Thread(target=check_face, args=(small.copy(),)).start()
    frame_count += 1

    with lock:
        if match:
            cv2.putText(frame, "MATCH!", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        else:
            cv2.putText(frame, "NO MATCH!", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

    cv2.imshow("video", frame)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
