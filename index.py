import cv2
import mediapipe as mp
import numpy as np

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
selected_filter = "none"
is_peace_sign_prev = False
filters = ["bw", "invert", "sepia", "blur", "edges", "cartoon", "neon", "sketch", "popart"]
filter_index = 0

# --- Filters ---
def apply_filter(region, filter_type):
    if filter_type == "bw":
        return cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

    elif filter_type == "invert":
        return cv2.bitwise_not(region)

    elif filter_type == "sepia":
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        # Convert to floating point for cv2.transform
        region_float = np.float32(region)
        sepia_result = cv2.transform(region_float, kernel)
        # Clip values to 255 and convert back to uint8
        return np.uint8(np.clip(sepia_result, 0, 255))

    elif filter_type == "blur":
        return cv2.GaussianBlur(region, (21, 21), 0)

    elif filter_type == "edges":
        edges = cv2.Canny(region, 100, 200)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    elif filter_type == "cartoon":
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        
        # Apply median blur to reduce noise
        gray_blurred = cv2.medianBlur(gray, 5)
        
        # Use Canny edge detection for fine outlines
        edges = cv2.Canny(gray_blurred, 100, 200)
        
        # Invert the edges to create white lines on a black background
        edges_inv = cv2.bitwise_not(edges)
        
        # Perform color quantization using K-Means clustering for the flat colors
        # Reshape the image to a list of pixels
        Z = region.reshape((-1, 3))
        # Convert to float32 for K-Means
        Z = np.float32(Z)

        # Define criteria and apply K-Means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        K = 8 # Number of colors to reduce to
        ret, label, center = cv2.kmeans(Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Now convert back to uint8 and reshape the posterized image
        center = np.uint8(center)
        posterized = center[label.flatten()]
        posterized_image = posterized.reshape((region.shape))
        
        # Combine the simplified colors and the black outlines
        cartoon_result = cv2.bitwise_and(posterized_image, posterized_image, mask=edges_inv)
        
        return cartoon_result

    elif filter_type == "neon":
        # Convert to grayscale and blur to smooth out edges
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Use Canny to get edges
        edges = cv2.Canny(blurred, 50, 150)
        
        # Darken the background instead of inverting
        dark_background = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        dark_background = cv2.multiply(dark_background, (0.25, 0.25, 0.25, 0)) # Reduce brightness to 25%
        
        # Create a colored version of the edges
        height, width, _ = region.shape
        neon_edges = np.zeros_like(region)
        
        # Assign different colors to the edges based on their location
        # This creates the multi-color effect
        for y in range(height):
            for x in range(width):
                if edges[y, x] > 0:
                    # Create a gradient effect for the neon glow
                    # Hue is based on the x-coordinate, saturation and value are fixed
                    hue = int((x / width) * 180) # OpenCV uses 0-179 for hue
                    # Create a single pixel HSV image
                    pixel_hsv = np.uint8([[[hue, 255, 255]]])
                    # Convert to BGR and apply to the neon_edges image
                    color_bgr = cv2.cvtColor(pixel_hsv, cv2.COLOR_HSV2BGR)[0, 0]
                    neon_edges[y, x] = color_bgr
        
        # Blend the neon edges with the darkened background
        neon_result = cv2.add(dark_background, neon_edges)
        return neon_result
    
    elif filter_type == "sketch":
        # Convert to grayscale
        gray_image = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        # Invert the grayscale image
        inverted_gray = cv2.bitwise_not(gray_image)
        # Apply Gaussian blur
        blurred_image = cv2.GaussianBlur(inverted_gray, (21, 21), 0)
        # Invert the blurred image
        inverted_blurred = cv2.bitwise_not(blurred_image)
        # Blend with the original grayscale image
        pencil_sketch = cv2.divide(gray_image, inverted_blurred, scale=256.0)
        return cv2.cvtColor(pencil_sketch, cv2.COLOR_GRAY2BGR)
    
    elif filter_type == "popart":
        # Convert to HSV color space
        hsv_image = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv_image)
        
        # Exaggerate saturation and value
        s = cv2.add(s, 50)
        v = cv2.add(v, 50)
        
        # Merge and convert back to BGR
        popart_result = cv2.merge([h, s, v])
        return cv2.cvtColor(popart_result, cv2.COLOR_HSV2BGR)

    else:
        return region

# Draw circular buttons
def draw_buttons(frame, selected_filter):
    global filters
    labels = [str(i+1) for i in range(len(filters))]
    for i, (f, lbl) in enumerate(zip(filters, labels)):
        x = 40 + i * 45
        y = 40
        color = (200, 200, 200) if f == selected_filter else (255, 255, 255)
        cv2.circle(frame, (x, y), 18, color, -1)
        cv2.circle(frame, (x, y), 18, (0, 0, 0), 2)
        cv2.putText(frame, lbl, (x - 7, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    points = []
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            x_thumb = int(hand_landmarks.landmark[4].x * w)
            y_thumb = int(hand_landmarks.landmark[4].y * h)
            x_index = int(hand_landmarks.landmark[8].x * w)
            y_index = int(hand_landmarks.landmark[8].y * h)
            
            points += [(x_thumb, y_thumb), (x_index, y_index)]
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
    if len(points) >= 4:
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
        region = frame[min_y:max_y, min_x:max_x]
        if region.size > 0:
            processed = apply_filter(region, selected_filter)
            if len(processed.shape) == 2:
                processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            frame[min_y:max_y, min_x:max_x] = processed
        cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), (0, 255, 0), 2)

    # Draw number buttons
    draw_buttons(frame, selected_filter)

    cv2.imshow("Hand Filter AR", frame)
    key = cv2.waitKey(1)
    if key == ord(' '):
        filter_index = (filter_index + 1) % len(filters)
        selected_filter = filters[filter_index]
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()
