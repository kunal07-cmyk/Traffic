import cv2
from ultralytics import YOLO # NEW: Import the YOLO library

# 1. Load the AI Model
# We are using 'yolov10n.pt' (Nano). It is the smallest and fastest version, 
# perfect for running on a standard laptop without a powerful GPU.
model = YOLO('yolov10n.pt') 

# 2. Load the video file
video_path = 'traffic.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open the video file.")

# 3. Process the video frame-by-frame
while cap.isOpened():
    success, frame = cap.read()
    
    if success:
        # Resize frame for better viewing
        frame = cv2.resize(frame, (1020, 500))

        # ---------------------------------------------------------
        # THE AI MAGIC HAPPENS HERE
        # ---------------------------------------------------------
        # Pass the current frame to the YOLO model to detect objects
        results = model(frame)
        
        # YOLO conveniently has a built-in .plot() function. 
        # This takes the original frame and automatically draws the 
        # bounding boxes and labels (like "car 0.89") right on it!
        annotated_frame = results[0].plot()
        # ---------------------------------------------------------

        # Display the NEW annotated frame instead of the original frame
        cv2.imshow('Traffic AI - Week 2 (Object Detection)', annotated_frame)
        
        # Changed waitKey to 1 so the video plays smoothly while processing
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        print("Video finished processing.")
        break

# 4. Clean up resources
cap.release()
cv2.destroyAllWindows()