import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import av
import time
import base64
import os
import joblib
from PIL import Image
from collections import deque
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode, RTCConfiguration

# --- [설정] 모델 테스트 결과 입력 (KPI용) ---
FIXED_MODEL_ACCURACY = 94.5  # 보고서에 적은 정확도 (상수)

# --- Page Configuration ---
st.set_page_config(page_title="AI Posture Correction Pro", page_icon="🐢", layout="wide")

# --- Load AI Model ---
@st.cache_resource
def load_model():
    try:
        return joblib.load('posture_model.pkl')
    except:
        return None

model = load_model()

# --- Audio Handling ---
def get_audio_html(file_path):
    if not os.path.exists(file_path):
        return ""
    with open(file_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    unique_id = time.time()
    return f"""
        <audio autoplay="true" style="display:none;">
            <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
        </audio>
        <div style="display:none;">{unique_id}</div>
    """

# --- Voice Script ---
def get_voice_script():
    js_code = """
        <script>
        window.lastPostureStatus = null;
        function speakPostureStatus(status) {
            if (!('speechSynthesis' in window)) return;
            var text = '';
            if (status === 'GOOD') { text = 'Posture is good.'; } 
            else if (status === 'MILD') { text = 'Posture is mild.'; } 
            else if (status === 'SEVERE') { text = 'Posture is severe.'; }
            if (text === '') return;
            var utterance = new SpeechSynthesisUtterance(text);
            utterance.lang = 'en-US';
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(utterance);
        }
        function updatePostureStatus(status) {
            if (window.lastPostureStatus === status) return;
            window.lastPostureStatus = status;
            speakPostureStatus(status);
        }
        </script>
    """
    return js_code

st.markdown("""
    <style>
    .good-text { color: #2ecc71; font-weight: bold; font-size: 40px; text-align: center; }
    .mild-text { color: #f1c40f; font-weight: bold; font-size: 40px; text-align: center; }
    .severe-text { color: #e74c3c; font-weight: bold; font-size: 40px; text-align: center; animation: blink 1s infinite; }
    .advice-box { background-color: #fff9c4; padding: 15px; border-radius: 10px; border-left: 5px solid #fbc02d; font-size: 18px; font-weight: bold; color: #333; margin-top: 10px; margin-bottom: 20px; }
    @keyframes blink { 50% { opacity: 0.5; } }
    .stProgress > div > div > div > div { background-color: #2ecc71; }
    
    /* KPI Box Style */
    .kpi-box {
        border: 1px solid #ddd;
        padding: 10px;
        border-radius: 5px;
        background-color: #f9f9f9;
        text-align: center;
        margin-bottom: 10px;
    }
    .kpi-title { font-size: 14px; color: #666; }
    .kpi-value { font-size: 24px; font-weight: bold; color: #333; }
    </style>
    """, unsafe_allow_html=True)

st.markdown(get_voice_script(), unsafe_allow_html=True)

st.title("🐢 AI Posture Correction Pro")
st.markdown("**Webcam:** Sit straight & Click 'Set Standard'. **Upload:** Auto-diagnosis using AI.")

mp_pose = mp.solutions.pose

# --- Helper: Distance → Probabilities ---
def distance_to_probs(distance, t_good=0.12, t_mild=0.28):
    d = float(distance)
    good_score = max(0.0, 1.0 - d / max(t_good, 1e-6))
    if d <= t_good: mild_score = d / max(t_good, 1e-6)
    elif d <= t_mild: mild_score = 1.0 - (d - t_good) / max(t_mild - t_good, 1e-6)
    else: mild_score = 0.0
    if d <= t_mild: severe_score = 0.0
    else: severe_score = min(1.0, (d - t_mild) / max(t_mild, 1e-6))
    scores = {"good": good_score, "mild": mild_score, "severe": severe_score}
    total = sum(scores.values())
    if total <= 0: return {"good": 1/3, "mild": 1/3, "severe": 1/3}
    for k in scores: scores[k] /= total
    return scores

# --- Helper: Feature extraction ---
def extract_features_from_landmarks(landmarks, img_shape):
    l_sh = landmarks[11]; r_sh = landmarks[12]
    center_x = (l_sh.x + r_sh.x) / 2.0; center_y = (l_sh.y + r_sh.y) / 2.0
    width = np.linalg.norm(np.array([l_sh.x, l_sh.y]) - np.array([r_sh.x, r_sh.y]))
    if width == 0: width = 1.0
    indices = [0, 2, 5, 7, 8, 11, 12]
    features = []; h, w, _ = img_shape; keypoints = {}
    for idx in indices:
        lm = landmarks[idx]
        norm_x = (lm.x - center_x) / width; norm_y = (lm.y - center_y) / width
        features.extend([norm_x, norm_y])
        px, py = int(lm.x * w), int(lm.y * h); keypoints[idx] = (px, py)
    return features, keypoints

# --- Helper: Draw Visuals ---
def draw_visuals(img, keypoints, pred):
    color = (0, 255, 0)
    if pred == "mild": color = (0, 255, 255)
    elif pred == "severe": color = (0, 0, 255)
    
    for _, (px, py) in keypoints.items(): cv2.circle(img, (px, py), 5, color, -1)
    if 11 in keypoints and 12 in keypoints: cv2.line(img, keypoints[11], keypoints[12], color, 2)
    if 0 in keypoints and 11 in keypoints and 12 in keypoints:
        sh_center = ((keypoints[11][0] + keypoints[12][0]) // 2, (keypoints[11][1] + keypoints[12][1]) // 2)
        cv2.line(img, sh_center, keypoints[0], color, 2)
    return img

# --- Video Processor (Webcam) ---
class VideoProcessor(VideoTransformerBase):
    def __init__(self):
        self.pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, model_complexity=1)
        self.baseline = None; self.calibrate_now = False
        self.distance_history = deque(maxlen=10)
        self.latest_probs = {"good": 0.0, "mild":
