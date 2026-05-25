import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math

# Webcam
cap = cv2.VideoCapture(0)

# Hand Detector
detector = HandDetector(maxHands=1)

# Classifier
classifier = Classifier(
    "D:\\Indian Sign Detection-master(FINAL)\\IndianSignDetection-master\\Model\\keras_model.h5",
    "D:\\Indian Sign Detection-master(FINAL)\\IndianSignDetection-master\\Model\\labels.txt"
)

# Parameters
offset = 20
imgSize = 300

labels = ["Hello", "I'm", "C", "A", "R", "O", "L"]

while True:
    success, img = cap.read()

    if not success:
        print("Failed to access webcam")
        continue

    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # White Background Image
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # ✅ SAFE CROP (Prevent out-of-bound error)
        y1 = max(0, y - offset)
        y2 = min(img.shape[0], y + h + offset)
        x1 = max(0, x - offset)
        x2 = min(img.shape[1], x + w + offset)

        imgCrop = img[y1:y2, x1:x2]

        # Skip if crop failed
        if imgCrop.size == 0:
            continue

        aspectRatio = h / w if w != 0 else 1

        if aspectRatio > 1:
            # Height is bigger
            k = imgSize / h
            wCal = math.ceil(k * w)

            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = math.ceil((imgSize - wCal) / 2)

            imgWhite[:, wGap:wGap + wCal] = imgResize

        else:
            # Width is bigger
            k = imgSize / w
            hCal = math.ceil(k * h)

            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = math.ceil((imgSize - hCal) / 2)

            imgWhite[hGap:hGap + hCal, :] = imgResize

        # ✅ CORRECT IMAGE FOR PREDICTION
        prediction, index = classifier.getPrediction(imgWhite)

        print("Prediction:", labels[index])

        # Display
        cv2.imshow("ImageCrop", imgCrop)
        cv2.imshow("ImageWhite", imgWhite)

    cv2.imshow("Image", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()