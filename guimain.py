import warnings
# Hide that pkg_resources deprecation UserWarning coming from pygame.pkgdata
warnings.filterwarnings("ignore", category=UserWarning, module="pygame.pkgdata")

import customtkinter as ctk
from PIL import Image
import cv2  # for webcam
import mediapipe as mp  # for points on face
import numpy as np  # for cal
import pygame  # sound import ki hai
import threading  # ye basically simultaneously run karne ke liye use hota hai
from collections import deque  # stores previous frames

#CONFIGURATION
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class DrowsinessApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window Setup
        self.title("EVA- Exhaustion Vigilance Alert")
        self.geometry("1100x700")

        # logic variables
        """
        EAR basically eyes ke vertical aur horizontal distance ka ratio hota hai.
        Agar eye khuli hai tho vertical distance zyada aur EAR bada hoga. vice versa
        EAR=(A+B)/(2*C)
        """
        self.alarm_file = "alarm.wav"
        self.min_ear_thresh = 0.11
        self.ear_thresh_ratio = 0.72
        self.mar_thresh_ratio = 1.6
        self.consecutive_frames = 12
        self.counter = 0
        self.alarm_active = False
        self.calibrating = True
        self.calibration_frames = 0
        self.calib_ear_list = []
        self.calib_mar_list = []

        # Thresholds (will be set by calibration)
        self.thresh_ear = 0.25
        self.thresh_mar = 0.5

        # Buffers
        self.ear_frame = deque(maxlen=6)
        self.mar_frame = deque(maxlen=6)

        # Mediapipe Setup
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        # Landmark Indices
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        self.MOUTH = [61, 81, 311, 291, 78, 308, 13, 14]

        # Audio Setup
        try:
            pygame.mixer.init()
        except Exception as e:
            print("Warning: pygame mixer init failed:", e)
        self.alarm_sound = None
        try:
            self.alarm_sound = pygame.mixer.Sound(self.alarm_file)
        except Exception:
            print("Warning: alarm.wav not found or failed to load. Alarm functionality disabled.")

        # GUI Layout
        self.setup_ui()

        # Camera Setup
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("Error: Cannot open camera. The app will run but without video.")

        # Start Loop
        self.update_frame()

    def setup_ui(self):
        # GRID LAYOUT
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        #LEFT SIDEBAR
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        self.logo_label = ctk.CTkLabel(self.sidebar, text="DROWSINESS DETECTOR", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # Status Label
        self.status_label = ctk.CTkLabel(self.sidebar, text="CALIBRATING...", text_color="#F1C40F", font=("Arial", 14, "bold"))
        self.status_label.grid(row=1, column=0, padx=20, pady=10)

        # Buttons
        self.btn_calibrate = ctk.CTkButton(self.sidebar, text="Recalibrate System", command=self.start_calibration)
        self.btn_calibrate.grid(row=2, column=0, padx=20, pady=10)

        self.btn_stop_alarm = ctk.CTkButton(self.sidebar, text="Stop Alarm", fg_color="#C0392B", hover_color="#E74C3C", command=self.stop_alarm)
        self.btn_stop_alarm.grid(row=3, column=0, padx=20, pady=10)

        # Metrics Panel
        self.metrics_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.metrics_frame.grid(row=4, column=0, padx=20, pady=30, sticky="ew")

        ctk.CTkLabel(self.metrics_frame, text="Eye Aspect Ratio (EAR)").pack(anchor="w")
        self.ear_progress = ctk.CTkProgressBar(self.metrics_frame, orientation="horizontal")
        self.ear_progress.set(0.5)
        self.ear_progress.pack(fill="x", pady=5)
        self.lbl_ear_val = ctk.CTkLabel(self.metrics_frame, text="0.00")
        self.lbl_ear_val.pack(anchor="e")

        ctk.CTkLabel(self.metrics_frame, text="Mouth Aspect Ratio (MAR)").pack(anchor="w")
        self.mar_progress = ctk.CTkProgressBar(self.metrics_frame, orientation="horizontal", progress_color="orange", mode="determinate")
        self.mar_progress.set(3)
        self.mar_progress.pack(fill="x", pady=5)
        self.lbl_mar_val = ctk.CTkLabel(self.metrics_frame, text="0.00")
        self.lbl_mar_val.pack(anchor="e")

        #RIGHT VIDEO AREA 
        self.video_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.video_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)

        self.video_label = ctk.CTkLabel(self.video_frame, text="")
        self.video_label.pack(expand=True, fill="both")

    # LOGIC HELPERS
    def euclid(self, a, b):
        return np.linalg.norm(a - b)

    def eye_ratio(self, eye_pts):
        A = self.euclid(eye_pts[1], eye_pts[5])
        B = self.euclid(eye_pts[2], eye_pts[4])
        C = self.euclid(eye_pts[0], eye_pts[3])
        if C == 0:
            return 0.0
        return (A + B) / (2.0 * C)

    def mouth_ratio(self, mouth_pts):
        A = self.euclid(mouth_pts[2], mouth_pts[6])
        B = self.euclid(mouth_pts[3], mouth_pts[5])
        C = self.euclid(mouth_pts[1], mouth_pts[7])
        D = self.euclid(mouth_pts[0], mouth_pts[4])
        if D == 0:
            return 0.0
        return (A + B + C) / (3.0 * D)

    def play_alarm_sound(self):
        if self.alarm_sound:
            try:
                self.alarm_sound.play(loops=-1)
            except Exception:
                pass

    def stop_alarm(self):
        if self.alarm_sound:
            try:
                self.alarm_sound.stop()
            except Exception:
                pass
        self.alarm_active = False
        self.status_label.configure(text="STATUS: ACTIVE", text_color="#00FF00")

    def start_calibration(self):
        self.stop_alarm()
        self.calibrating = True
        self.calibration_frames = 0
        self.calib_ear_list = []
        self.calib_mar_list = []
        self.status_label.configure(text="CALIBRATING...", text_color="#F1C40F")

    def update_frame(self):
        if not hasattr(self, "cap") or not self.cap.isOpened():
            self.after(500, self.update_frame)
            return

        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face = results.multi_face_landmarks[0]

                left_pts = np.array([[face.landmark[i].x * w, face.landmark[i].y * h] for i in self.LEFT_EYE])
                right_pts = np.array([[face.landmark[i].x * w, face.landmark[i].y * h] for i in self.RIGHT_EYE])
                mouth_pts = np.array([[face.landmark[i].x * w, face.landmark[i].y * h] for i in self.MOUTH])

                left_ear = self.eye_ratio(left_pts)
                right_ear = self.eye_ratio(right_pts)
                ear = (left_ear + right_ear) / 2.0
                mar = self.mouth_ratio(mouth_pts)

                self.ear_frame.append(ear)
                self.mar_frame.append(mar)
                smooth_ear = np.mean(self.ear_frame) if len(self.ear_frame) > 0 else 0.0
                smooth_mar = np.mean(self.mar_frame) if len(self.mar_frame) > 0 else 0.0

                # GUI (sidebar unchanged)
                self.lbl_ear_val.configure(text=f"{smooth_ear:.2f}")
                self.ear_progress.set(min(smooth_ear / 0.4, 1.0))

                self.lbl_mar_val.configure(text=f"{smooth_mar:.2f}")
                self.mar_progress.set(min(smooth_mar / 0.6, 1.0))

                # --- LOGIC HANDLING & CENTERED OVERLAYS ON VIDEO ---
                if self.calibrating:
                    self.calibration_frames += 1
                    self.calib_ear_list.append(smooth_ear)
                    self.calib_mar_list.append(smooth_mar)

                    # CENTER-ALIGNED CALIBRATION MESSAGE (centered & with background)
                    msg = f"Keep your face straight and eyes open: {min(int(self.calibration_frames/90*100),100)}%"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.7
                    thickness = 2
                    (text_w, text_h), baseline = cv2.getTextSize(msg, font, font_scale, thickness)
                    x = w // 2 - text_w // 2
                    y = 100

                    # draw semi-transparent background for readability
                    overlay = frame.copy()
                    rect_x1 = x - 10
                    rect_y1 = y - text_h - 10
                    rect_x2 = x + text_w + 10
                    rect_y2 = y + baseline + 5
                    cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

                    cv2.putText(frame, msg, (x, y), font, font_scale, (0, 255, 255), thickness)

                    if self.calibration_frames > 90:
                        base_ear = np.mean(self.calib_ear_list) if self.calib_ear_list else self.thresh_ear
                        self.thresh_ear = max(self.min_ear_thresh, base_ear * self.ear_thresh_ratio)
                        base_mar = np.mean(self.calib_mar_list) if self.calib_mar_list else self.thresh_mar
                        self.thresh_mar = base_mar * self.mar_thresh_ratio

                        self.calibrating = False
                        self.status_label.configure(text="STATUS: ACTIVE", text_color="#00FF00")
                        print(f"New Thresholds - EAR: {self.thresh_ear:.3f}, MAR: {self.thresh_mar:.3f}")

                else:
                    # YAWNING DETECTED — CENTER (with background)
                    if smooth_mar > self.thresh_mar:
                        msg = "YAWNING DETECTED ! PLEASE TAKE A BREAK"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.7
                        thickness = 2
                        (text_w, text_h), baseline = cv2.getTextSize(msg, font, font_scale, thickness)
                        x = w // 2 - text_w // 2
                        y = 100

                        overlay = frame.copy()
                        rect_x1 = x - 12
                        rect_y1 = y - text_h - 12
                        rect_x2 = x + text_w + 12
                        rect_y2 = y + baseline + 8
                        cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
                        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                        cv2.putText(frame, msg, (x, y), font, font_scale, (0, 0, 255), thickness)
                        self.counter = 0
                        if self.alarm_active:
                            self.stop_alarm()

                    # DROWSINESS ALERT — CENTER (with background)
                    elif smooth_ear < self.thresh_ear:
                        self.counter += 1
                        if self.counter >= self.consecutive_frames:
                            if not self.alarm_active:
                                self.alarm_active = True
                                threading.Thread(target=self.play_alarm_sound, daemon=True).start()
                                self.status_label.configure(text="WAKE UP!", text_color="#FF0000")

                            msg = "DROWSINESS ALERT ! PLEASE TAKE A BREAK"
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            font_scale = 0.7
                            thickness = 2
                            (text_w, text_h), baseline = cv2.getTextSize(msg, font, font_scale, thickness)
                            x = w // 2 - text_w // 2
                            y = 100

                            overlay = frame.copy()
                            rect_x1 = x - 12
                            rect_y1 = y - text_h - 12
                            rect_x2 = x + text_w + 12
                            rect_y2 = y + baseline + 8
                            cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
                            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                            cv2.putText(frame, msg, (x, y), font, font_scale, (0, 0, 255), thickness)
                    else:
                        self.counter = 0
                        if self.alarm_active:
                            self.stop_alarm()

            else:
                # NO FACE DETECTED — CENTER (with background)
                msg = "No face detected"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                thickness = 2
                (text_w, text_h), baseline = cv2.getTextSize(msg, font, font_scale, thickness)
                x = w // 2 - text_w // 2
                y = 100

                overlay = frame.copy()
                rect_x1 = x - 10
                rect_y1 = y - text_h - 10
                rect_x2 = x + text_w + 10
                rect_y2 = y + baseline + 5
                cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                cv2.putText(frame, msg, (x, y), font, font_scale, (0, 0, 255), thickness)
                self.ear_frame.clear()
                self.mar_frame.clear()
                self.counter = 0
                if self.alarm_active:
                    self.stop_alarm()

            # Convert for Tkinter and preserve aspect ratio to fill video_frame area
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            display_w = self.video_frame.winfo_width()
            display_h = self.video_frame.winfo_height()
            if display_w > 10 and display_h > 10:
                img_ratio = img.width / img.height
                target_ratio = display_w / display_h
                if target_ratio > img_ratio:
                    new_h = display_h
                    new_w = int(new_h * img_ratio)
                else:
                    new_w = display_w
                    new_h = int(new_w / img_ratio)
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(img.width, img.height))
            self.video_label.configure(image=ctk_img)
            self.video_label.image = ctk_img

        self.after(10, self.update_frame)

    def on_close(self):
        self.stop_alarm()
        if hasattr(self, "cap") and self.cap.isOpened():
            self.cap.release()
        try:
            self.face_mesh.close()
        except Exception:
            pass
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    app = DrowsinessApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
