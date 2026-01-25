import cv2# for webcam
import mediapipe as mp# for points on face
import numpy as np# for cal 
import time# time
import pygame #sound import ki hai
import threading #ye basically simultaneously run karne ke liye use hota hai
from collections import deque # stores previous frames

"""
EAR basically eyes ke vertical aur horizontal distance ka ratio hota hai.
Agar eye khuli hai tho vertical distance zyada aur EAR bada hoga. vice versa
EAR=(A+B)/(2*C)
A = distance between upper eyelid & lower eyelid (first vertical line)
B = distance between upper eyelid & lower eyelid (second vertical line)
C = distance between left & right corners of the eye (horizontal line)
basically hexagon shape banti hai jab eye detect karta hai
"""
alarm="alarm.wav"  #yaha koi sound daal do   
min_thresh=0.11#minimum Eye Aspect Ratio EAR. Agar calculation galat bhi ho jaye, tab bhi system iss se neeche value nahi lene dega.
thresh_ratio=0.72  #threshold = baselineEAR * thresh_ratio isse decide hoga driver kab sleepy hai. ye value net par avalible hai
min_mar_thresh = 0.55 # NO yawn threshold below this
thresh_ratio_mar = 1.6 # MAR threshold = baseline * ratio
# Mediapipe
#face_mesh(user defined)=mp.solutions.face_mesh(system made)
#face_mesh(user defined)=face_mesh(system made).FaceMesh(system defined class no need for self. automatically le lega)
face_mesh=mp.solutions.face_mesh #ye part face detection aur landmark mapping ke liye hota hai.
face_mesh=face_mesh.FaceMesh(
    static_image_mode=False, # live video
    max_num_faces=1, #only one face detect
    refine_landmarks=True, # detailed points
    min_detection_confidence=0.6, #Face detect karne ke liye minimum confidence 60% hone chahiye. Agar kam hua to ignore karega.
    min_tracking_confidence=0.6 #Once face detect ho gaya, tracking continue karne ke liye confidence level.
    #Ye last ke three jo hai vo accurate banane ke liye lagaye hai.
)
#ye standard google par eye ke points hai.DO NOT TOUCH IT.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61,81,311,291,78,308,13,14]
#ye code sound play hone ke liye use hota hai. isme mei pygame use hua hai. iska syntax google par mil jayega.
pygame.mixer.init()
alarm_sound=None
if alarm:
    try:
        alarm_sound=pygame.mixer.Sound(alarm)
    except Exception as e:
        print("Alert!!",e)
        alarm_sound=None
#in function se sound play aur stop hogi. ye pygame ne banaye hai
def PlayAlarm():
    if alarm_sound:
        try:
            alarm_sound.play(loops=-1)
        except Exception as e:
            print("Alert!!", e)
def StopAlarm():
    if alarm_sound:
        try:
            alarm_sound.stop()
        except:
            pass

def euclid(a,b):
    return np.linalg.norm(a-b)
#dist b/w two points
#isse dist between vector ka magnitude aata hai agar hum direct a-b karenge tho siff coodinate aa jayenge
def eyeRatio(eyePts):
    A=euclid(eyePts[1],eyePts[5])
    B=euclid(eyePts[2],eyePts[4])
    C=euclid(eyePts[0],eyePts[3])
    if C==0:
        return 0.0
    return (A+B)/(2.0*C)
def mouthRatio(mouthPts):
    A=euclid(mouthPts[2],mouthPts[6])
    B=euclid(mouthPts[3],mouthPts[5])
    C=euclid(mouthPts[1],mouthPts[7])
    D=euclid(mouthPts[0],mouthPts[4])
    if D==0:
        return 0.0
    return (A+B+C)/(3.0*D)
# ye accurate banata hai program ko
EarFrame=deque(maxlen=6)
MarFrame=deque(maxlen=6)
# webcam
cap=cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(1.0)
if not cap.isOpened():
    print("Can't open Camera")
    exit()
#ye code eyes ki fielding set karta hai
print("Please look into camera for 3 seconds with eyes open.")
earSamples=[]
t= time.time()
while time.time()-t< 3:
    ret,frame = cap.read()
    if not ret:
        continue
    frame=cv2.flip(frame,1) #selfie camera aa jata hai
    h,w=frame.shape[:2]#2d
    rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results=face_mesh.process(rgb)#Image ko analyze karta hai
    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0] #0 isleye taki first face recognize ho
        left_eye=np.array([[face.landmark[i].x * w, face.landmark[i].y * h] for i in LEFT_EYE])
        right_eye=np.array([[face.landmark[i].x * w, face.landmark[i].y * h] for i in RIGHT_EYE])
        left_ear=eyeRatio(left_eye)
        right_ear=eyeRatio(right_eye)
        ear=(left_ear+right_ear)/2.0
        earSamples.append(ear)
    # show small preview during calibration
    cv2.putText(frame,"Keep your eyes open",(10,30), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    #cv2.putText(image, text, org x,y, font, fontscale, color, thickness)
    cv2.imshow("Please wait", frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break
if len(earSamples)==0:
    print("No face detected. Restart the web")
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    pygame.mixer.quit()
    exit()
baseline_ear=float(np.mean(earSamples))
dynamic_thresh=max(min_thresh, baseline_ear*thresh_ratio)
#ye mouth ki fielding set karne ke liye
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
        face_landmarks=result.multi_face_landmarks[0]
        mouthPts=np.array([(face_landmarks.landmark[i].x*w,face_landmarks.landmark[i].y*h) for i in MOUTH])
        mar=mouthRatio(mouthPts)
        marSamples.append(mar)
    cv2.putText(frame,"Keep your face straight",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    cv2.imshow("Please Wait",frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break
if len(marSamples)==0:
    print("No face detected.Restart the web")
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    exit()
avg_mar = np.mean(marSamples)
yawn_threshold = avg_mar*thresh_ratio_mar
yawn_threshold = max(yawn_threshold, min_mar_thresh)
#yaha se chalega main wala
counter=0 #count karega kitne consecutive frames tak aankh band hai
alarm_active=False #Alarm chal raha hai ya nahi check karta hai
while True:
    ret,frame=cap.read()
    if not ret:
        break
    #ret(True/False)kya camera ne frame diya?
    # frame current video frame
    # Agar ret False hai matlab frame nahi mila tho loop se bahar aa jao.
    frame=cv2.flip(frame, 1)
    h,w=frame.shape[:2]
    rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results=face_mesh.process(rgb)
    ear_val=None
    mar_value=None
    left_ear=right_ear = 0.0 #taki program crash naa ho
    if results.multi_face_landmarks:
        face=results.multi_face_landmarks[0]
        #eyes pts
        left_eye=np.array([[face.landmark[i].x * w, face.landmark[i].y * h] for i in LEFT_EYE])
        right_eye=np.array([[face.landmark[i].x * w, face.landmark[i].y * h] for i in RIGHT_EYE])
        left_ear=eyeRatio(left_eye)
        right_ear=eyeRatio(right_eye)
        ear_val=(left_ear+right_ear)/2.0
        #smoothing
        EarFrame.append(ear_val)
        smooth_ear=float(np.mean(EarFrame))
        #mouth pts
        mouthPts=np.array([(face.landmark[i].x*w,
                             face.landmark[i].y*h) for i in MOUTH])
        mar_value=mouthRatio(mouthPts)
        MarFrame.append(mar_value)
        smooth_mar=np.mean(MarFrame)

        # ---------------- COMBINED PRIORITY LOGIC ----------------
        yawning_now=False

        # YAWN CHECK (PRIORITY)
        if smooth_mar>yawn_threshold:
            if smooth_ear>=dynamic_thresh:   # eyes open = genuine yawn
                yawning_now=True
                cv2.putText(frame,"Yawning Detected. Please Take a break",
                            (30,80),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),3)
                # stop drowsiness alarm if playing
                if alarm_active:
                    StopAlarm()
                    alarm_active=False

                # YAWN & DROWSINESS PRIORITY LOGIC

        yawning = smooth_mar > yawn_threshold
        eyes_closed = smooth_ear < dynamic_thresh

        # ---- CASE 1: YAWNING (eyes open OR closed both allowed) ----
        if yawning:

            # If alarm was running from previous drowsiness → stop it
            counter = 0
            if alarm_active:
                StopAlarm()
                alarm_active = False

            # Yawn detection message ALWAYS
            cv2.putText(frame,"Yawning Detected. Please Take a break",
                        (30,80),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),3)

        # ---- CASE 2: NOT YAWNING → Normal drowsiness logic ----
        else:

            if eyes_closed:
                counter += 1
            else:
                counter = 0
                if alarm_active:
                    StopAlarm()
                    alarm_active = False

            if counter >= 12 and not alarm_active:
                alarm_active = True
                # start alarm in thread so UI doesn't block
                alarm_thread = threading.Thread(target=PlayAlarm, daemon=True) #daemon ka matlab hai agar program bandh ho jaye tho alarm bhi bandh ho jayega
                alarm_thread.start()
            if alarm_active:
                cv2.putText(frame, "DROWSINESS ALERT!", (200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
    else:
        # no face found: clear buffer slowly and reset counters (avoid false alarm)
        EarFrame.clear()
        counter = 0
        if alarm_active:
            StopAlarm()
            alarm_active = False
        cv2.putText(frame, "No face detected", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255),2)
    cv2.imshow("EVA Activated", frame)
    key=cv2.waitKey(1) & 0xFF
    if key==ord('q'):
        break
    elif key==ord('c'):
        # quick re-calibration on key press 'c'
        print("Re-calculating. Please keep your eyes open and look into the camera.")
        baseline_samples=[]
        t=time.time()
        while time.time()-t < 3:
            ret2,frame2=cap.read()
            if not ret2:
                continue
            frame2=cv2.flip(frame2, 1)
            h2,w2=frame2.shape[:2]
            r2=cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
            res2=face_mesh.process(r2)
            if res2.multi_face_landmarks:
                face2=res2.multi_face_landmarks[0]
                lefte=np.array([[face2.landmark[i].x * w2, face2.landmark[i].y * h2] for i in LEFT_EYE])
                righte = np.array([[face2.landmark[i].x * w2, face2.landmark[i].y * h2] for i in RIGHT_EYE])
                lefta = eyeRatio(lefte); ra = eyeRatio(righte)
                baseline_samples.append((lefta + ra)/2.0)
            cv2.putText(frame2, "Re-calculating...", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255),2)
            cv2.imshow("Done!", frame2)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        if baseline_samples:
            baseline_ear = float(np.mean(baseline_samples))
            dynamic_thresh = max(min_thresh, baseline_ear * thresh_ratio)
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
            yawn_threshold = new_baseline * thresh_ratio_mar
            yawn_threshold = max(yawn_threshold, min_mar_thresh)
StopAlarm()
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
pygame.mixer.quit()

cv2.destroyAllWindows()
face_mesh.close()
pygame.mixer.quit()
