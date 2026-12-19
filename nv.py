import cv2
import numpy as np

# Initialize Camera
webcam = cv2.VideoCapture(0)

# Create a CLAHE object (Contrast enhancement)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

print("Advanced NV System Active. Press 'q' to exit.")

while True:
    ret, frame = webcam.read()
    if not ret: break

    # 1. Convert to grayscale for processing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Denoise (Bilateral Filter - removes grain, keeps edges)
    # 9 is diameter, 75/75 are color/space sigma (adjust for more/less blur)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)

    # 3. Enhance Local Contrast (CLAHE)
    enhanced = clahe.apply(denoised)

    # 4. Professional P43 Green Phosphor Color Mapping
    # Create an empty 3-channel image
    nv_frame = np.zeros_like(frame)
    # Channel mapping for 'military green' look
    nv_frame[:, :, 0] = enhanced // 2    # Blue channel (dim)
    nv_frame[:, :, 1] = enhanced         # Green channel (primary)
    nv_frame[:, :, 2] = enhanced // 4    # Red channel (dimmer)

    cv2.imshow('Professional Grade NV Simulation', nv_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

webcam.release()
cv2.destroyAllWindows()







