import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
face_mesh=mp.solutions.face_mesh
face_mesh=face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
MOUTH = [61,81,311,291,78,308,13,14]
def euclid(a,b):
    return np.linalg.norm(a-b)
def mouthRatio(mouthPts):
    A=euclid(mouthPts[2],mouthPts[6])
    B=euclid(mouthPts[3],mouthPts[5])
    C=euclid(mouthPts[1],mouthPts[7])
    D=euclid(mouthPts[0],mouthPts[4])
    if D==0:
        return 0.0
    return(A+B+C)/(3.0*D)
MarFrame=deque(maxlen=6)
cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
time.sleep(1.0)
if not cap.isOpened():
    print("Can't open the camera")
    exit()
print("Please look into the camera for 3 seconds.")
marSamples=[]
t=time.time()
while time.time()-t<3:
    ret,frame=cap.read()
    if not ret:
        continue
    frame=cv2.flip(frame,1)
    h,w=frame.shape[:2]
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result=face_mesh.process(rgb)
    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            mouthPts = np.array(
                [(int(face_landmarks.landmark[i].x*w),
                  int(face_landmarks.landmark[i].y*h)) for i in MOUTH]
            )
            mar=mouthRatio(mouthPts)
            marSamples.append(mar)
    cv2.putText(frame,"Keep your face straight",(10,30), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    cv2.imshow("Please Wait",frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break
if len(marSamples)==0:
    print("No face detected.Restart the web")
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    exit()
min_mar_thresh = 0.55      
thresh_ratio = 1.6

avg_mar = np.mean(marSamples)
yawn_threshold = avg_mar * thresh_ratio
yawn_threshold = max(yawn_threshold, min_mar_thresh)


while True:
    ret,frame=cap.read()
    if not ret:
        break
    frame=cv2.flip(frame,1)
    h,w=frame.shape[:2]
    rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result=face_mesh.process(rgb)
    mar_value=None
    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            mouthPts = np.array(
                [(int(face_landmarks.landmark[i].x * w),
                  int(face_landmarks.landmark[i].y * h)) for i in MOUTH]
            )
            mar_value = mouthRatio(mouthPts)
            MarFrame.append(mar_value)
    if len(MarFrame)>0:
        avg_current_mar=np.mean(MarFrame)
        if avg_current_mar>yawn_threshold:
            cv2.putText(frame,"Yawning Detected. Please Take a break",(30,80),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),3)
    cv2.imshow("Yawn Detection",frame)
    key=cv2.waitKey(1) & 0xFF
    if key==ord('q'):
        break
    elif key==ord('c'):
        print("Re-calculating. Please keep your mouth closed and look into the camera.")
        baseline_samples=[]
        t=time.time()
        while time.time()-t<3:
            ret2,frame2=cap.read()
            if not ret2:
                continue
            frame2=cv2.flip(frame2, 1)
            h2,w2=frame2.shape[:2]
            r2=cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
            res2=face_mesh.process(r2)

            if res2.multi_face_landmarks:
                face2=res2.multi_face_landmarks[0]
                mouthPts=np.array([
                [face2.landmark[i].x * w2, face2.landmark[i].y * h2] for i in MOUTH])
                mar=mouthRatio(mouthPts)
                baseline_samples.append(mar)

            cv2.putText(frame2,"Re-calculating...",(10, 30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
            cv2.imshow("Yawn Detection",frame2)
            if cv2.waitKey(1) & 0xFF==ord('q'):
                break
        if baseline_samples:
            new_baseline = float(np.mean(baseline_samples))
            yawn_threshold = new_baseline * thresh_ratio
            yawn_threshold = max(yawn_threshold, min_mar_thresh)

        
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
exit()



    
