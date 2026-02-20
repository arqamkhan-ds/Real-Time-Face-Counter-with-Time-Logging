import cv2 as cv
from datetime import datetime

# Load face detection model
face_cascade = cv.CascadeClassifier(
    cv.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open webcam
cap = cv.VideoCapture(0)

# Low resolution (smooth for weak laptop)
cap.set(3, 640)
cap.set(4, 480)

previous_face_count = -1  # to track changes

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    face_count = len(faces)

    # Log only if face count changes
    if face_count != previous_face_count:
        time_now = datetime.now().strftime("%H:%M:%S")

        with open("faces_log.txt", "a") as file:
            file.write(f"Faces: {face_count} | Time: {time_now}\n")

        previous_face_count = face_count

    # Draw rectangles
    for (x, y, w, h) in faces:
        cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Show face count on screen
    cv.putText(
        frame,
        f"Faces: {face_count}",
        (20, 40),
        cv.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv.imshow("Face Counter", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()