import os
from urllib.parse import quote_plus

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib import cm

# Optional AI assistant. It works online only if a package AND an API key exist.
# Priority: Gemini (free tier available) -> Claude (paid) -> offline guide mode.
try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None
try:
    import anthropic
except ImportError:
    anthropic = None

# -----------------------------
# CONFIG
# -----------------------------
CLASS_NAMES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']
CONFIDENCE_THRESHOLD = 60.0  # below this, show a warning
LLM_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")        # Claude (paid)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.7-flash")          # Gemini (free tier available)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# -----------------------------
# TUMOR INFORMATION (general education only)
# -----------------------------
TUMOR_INFO = {
    "glioma": {
        "title": "Glioma",
        "icon": "🔴",
        "what": (
            "A glioma starts in the glial cells, the supportive tissue of the brain. "
            "Gliomas range from slow-growing to fast-growing, and doctors grade them "
            "to describe how abnormal the cells look. Only a specialist can confirm "
            "the exact type and grade."
        ),
        "symptoms": [
            "Headaches that keep coming back or slowly get worse",
            "Seizures",
            "Weakness or numbness, often on one side of the body",
            "Difficulty speaking or finding words",
            "Changes in memory, behavior or personality",
        ],
        "management": (
            "Treatment depends on type, grade and location. It may include surgery, "
            "radiation therapy, chemotherapy or a combination, planned by a team of specialists."
        ),
        "dos": [
            "Consult a neurologist or neurosurgeon as soon as possible",
            "Carry your MRI images and reports to every appointment",
            "Note down symptoms and when they happen (especially seizures)",
            "Ask about getting a second opinion before major decisions",
            "Follow the treatment and follow-up plan your doctor gives you",
            "Lean on family, friends or support groups",
        ],
        "donts": [
            "Do not treat this app's result as a diagnosis",
            "Do not delay seeing a doctor",
            "Do not self-medicate or try unproven 'cures'",
            "Do not stop prescribed medicines (e.g. for seizures) suddenly",
            "Do not drive or do risky activities if you have had seizures, until your doctor allows it",
        ],
    },
    "meningioma": {
        "title": "Meningioma",
        "icon": "🟠",
        "what": (
            "A meningioma grows from the meninges, the protective layers around the brain "
            "and spinal cord. Most meningiomas are benign and slow-growing, and some "
            "never cause problems. A small number are faster-growing, so a specialist "
            "must assess each case."
        ),
        "symptoms": [
            "Often none, and it may be found by chance on a scan",
            "Headaches",
            "Changes in vision",
            "Weakness or numbness",
            "Seizures or memory problems (depending on location)",
        ],
        "management": (
            "Small meningiomas without symptoms are often just monitored with regular scans. "
            "Larger or symptomatic ones may need surgery and/or radiation."
        ),
        "dos": [
            "Consult a neurosurgeon or neurologist for a proper assessment",
            "Keep all follow-up MRI appointments if monitoring is advised",
            "Report new symptoms quickly (vision changes, seizures, worsening headaches)",
            "Keep copies of all scans and reports",
            "Ask your doctor what 'watch and wait' means for your case",
        ],
        "donts": [
            "Do not assume 'benign' means it can be ignored",
            "Do not skip follow-up scans",
            "Do not rely on this app's result as a diagnosis",
            "Do not self-medicate or use unproven remedies",
        ],
    },
    "pituitary": {
        "title": "Pituitary Tumor",
        "icon": "🟣",
        "what": (
            "A pituitary tumor grows in the pituitary gland at the base of the brain, "
            "which controls many hormones. Most are benign growths called adenomas. "
            "They can change hormone levels, and a larger one can press on the nerves "
            "that carry vision."
        ),
        "symptoms": [
            "Vision problems, especially loss of side vision",
            "Headaches",
            "Hormone effects such as irregular periods, unusual milk production, fatigue or weight changes",
            "Changes in body growth or energy level",
        ],
        "management": (
            "Options include medicines (for example for prolactin-producing tumors), "
            "surgery (often through the nose) and sometimes radiation. Hormone levels "
            "are usually checked with blood tests."
        ),
        "dos": [
            "See an endocrinologist and a neurosurgeon",
            "Get hormone blood tests and an eye / visual-field check if advised",
            "Take prescribed hormone medicines exactly as directed",
            "Report any change in vision quickly",
            "Keep regular follow-up appointments",
        ],
        "donts": [
            "Do not ignore vision changes",
            "Do not stop hormone medicines suddenly",
            "Do not take hormone supplements on your own",
            "Do not rely on this app's result as a diagnosis",
        ],
    },
    "no_tumor": {
        "title": "No Tumor Detected",
        "icon": "🟢",
        "what": (
            "The model did not find patterns that it associates with the three tumor types "
            "it knows. This is NOT a guarantee that the scan is normal. The model can "
            "miss tumors and it can't detect other conditions."
        ),
        "symptoms": [
            "If you have persistent headaches, seizures, vision changes or weakness, "
            "see a doctor even if this result says 'no tumor'",
        ],
        "management": "No tumor-specific action is suggested by this result alone.",
        "dos": [
            "Have the scan reviewed by a radiologist or doctor",
            "See a doctor if symptoms continue or get worse",
            "Keep your scan and reports for future comparison",
        ],
        "donts": [
            "Do not treat this as an all-clear",
            "Do not ignore ongoing symptoms because of this result",
        ],
    },
}

EMERGENCY_SIGNS = [
    "Sudden, severe headache",
    "A seizure (especially for the first time)",
    "Sudden weakness, numbness or trouble speaking",
    "Sudden loss of vision or severe confusion",
]

# -----------------------------
# WHICH DOCTOR TO SEE (general guidance)
# -----------------------------
CARE_GUIDE = {
    "glioma": {
        "doctors": ["Neurosurgeon", "Neurologist", "Cancer specialist (oncologist) and radiation oncologist, as advised by the neurosurgeon"],
        "ask": [
            "What type and grade is this, and how will it be confirmed?",
            "Is surgery needed, and what are the other options?",
            "Do I need a second opinion or a tumor-board discussion?",
        ],
    },
    "meningioma": {
        "doctors": ["Neurosurgeon", "Neurologist (for symptoms and follow-up)"],
        "ask": [
            "Does it need treatment now, or only regular follow-up scans?",
            "How often should I repeat the MRI?",
            "Which symptoms should make me return urgently?",
        ],
    },
    "pituitary": {
        "doctors": ["Neurosurgeon", "Endocrinologist (hormone specialist)", "Eye doctor for a visual-field check"],
        "ask": [
            "Which hormone tests do I need?",
            "Is medicine enough, or is surgery advised?",
            "Is my eyesight being affected?",
        ],
    },
    "no_tumor": {
        "doctors": ["Neurologist or a general physician, only if symptoms continue"],
        "ask": [
            "Could my symptoms have another cause?",
            "Should the scan be reviewed by a radiologist?",
        ],
    },
}

# -----------------------------
# HOSPITALS: Faridabad and Delhi NCR
# Only hospitals whose own web pages show neurosurgery / brain tumor services.
# Checked from the hospitals' websites in Nov 2026. Always confirm department,
# OPD timings and fees with the hospital before visiting.
# -----------------------------
HOSPITALS = [
    {"name": "Sarvodaya Hospital (Sector 8)", "region": "Faridabad", "area": "Sector 8, YMCA Road, Faridabad",
     "type": "Private", "specialties": "Neurosurgery; Neurology",
     "note": "Neurosurgery department lists brain tumour surgery and 3T MRI.",
     "maps": "Sarvodaya Hospital Sector 8 Faridabad",
     "website": "https://www.sarvodayahospital.com/treatment/brain-tumour"},
    {"name": "Amrita Hospital, Faridabad", "region": "Faridabad", "area": "Faridabad",
     "type": "Private", "specialties": "Neurosurgery; Neurosciences",
     "note": "Neurosurgery department with image-guided micro neurosurgery.",
     "maps": "Amrita Hospital Faridabad",
     "website": "https://amritahospitals.org/faridabad/department/neurosciences/neurosurgery"},
    {"name": "Fortis Escorts Hospital, Faridabad", "region": "Faridabad", "area": "Faridabad",
     "type": "Private", "specialties": "Neurosurgery",
     "note": "Neuro and spine surgery with neuro-navigation and awake brain surgery.",
     "maps": "Fortis Escorts Hospital Faridabad",
     "website": "https://www.fortishealthcare.com/lp/best-neuro-spine-fortis-escorts-hospital-faridabad"},
    {"name": "AIIMS, New Delhi", "region": "Delhi", "area": "Ansari Nagar, New Delhi",
     "type": "Government", "specialties": "Neurosurgery",
     "note": "Department of Neurosurgery; large government referral centre, expect long queues.",
     "maps": "AIIMS New Delhi",
     "website": "https://www.aiims.edu"},
    {"name": "Max Super Speciality Hospital, Saket", "region": "Delhi", "area": "Saket, New Delhi",
     "type": "Private", "specialties": "Neurosurgery; Neurology",
     "note": "Departments of neurosurgery and neurology.",
     "maps": "Max Super Speciality Hospital Saket",
     "website": "https://maxhealthcare.in/saket/hospital/best-brain-tumor-supratentorail-hospital-saket"},
    {"name": "BLK-Max Super Speciality Hospital", "region": "Delhi", "area": "New Delhi",
     "type": "Private", "specialties": "Neurosurgery",
     "note": "Brain tumor surgery; CyberKnife radiation technology is listed.",
     "maps": "BLK-Max Super Speciality Hospital New Delhi",
     "website": "https://www.blkmaxhospital.com"},
    {"name": "Manipal Hospitals, Delhi (Dwarka)", "region": "Delhi", "area": "Dwarka, New Delhi",
     "type": "Private", "specialties": "Neurosurgery",
     "note": "Neurosurgery department with brain tumor surgery.",
     "maps": "Manipal Hospital Dwarka New Delhi",
     "website": "https://www.manipalhospitals.com/delhi/specialities/neurosurgery/"},
    {"name": "Medanta - The Medicity", "region": "Gurugram", "area": "Gurugram",
     "type": "Private", "specialties": "Neurosurgery; Neurosciences",
     "note": "Neurosciences and brain tumor treatment listed.",
     "maps": "Medanta The Medicity Gurugram",
     "website": "https://www.medanta.org"},
    {"name": "Fortis Memorial Research Institute", "region": "Gurugram", "area": "Gurugram",
     "type": "Private", "specialties": "Neurosurgery",
     "note": "Neurosurgery department listed on the Fortis website.",
     "maps": "Fortis Memorial Research Institute Gurugram",
     "website": "https://www.fortishealthcare.com/international-patients/specialties/neurosurgery"},
    {"name": "Apollo Hospitals, Gurugram", "region": "Gurugram", "area": "Gurugram",
     "type": "Private", "specialties": "Neurosurgery",
     "note": "Brain tumor surgery service listed.",
     "maps": "Apollo Hospitals Gurugram",
     "website": "https://www.apollohospitals.com/gurugram/procedures/brain-tumor-surgery"},
]

EMERGENCY_REPLY = (
    "🚨 **What you describe can be a medical emergency.** Please do not wait for an app or a chatbot. "
    "Call **112** (India's emergency number) or go to the nearest hospital emergency department right now, "
    "and ask someone to stay with you."
)
SELF_HARM_REPLY = (
    "I'm really sorry you're feeling this way. You deserve support right now. If you may act on these "
    "thoughts or are in immediate danger, please call **112** or go to the nearest emergency department. "
    "You can also call the **Tele-MANAS helpline at 14416** (India, free). If you can, tell a family member "
    "or friend how you feel and ask them to be with you."
)
DOSE_REPLY = (
    "I can't advise on medicines, doses or specific treatments, because that must be decided by your "
    "doctor after examining you and your reports. Please ask your neurosurgeon, neurologist or "
    "pharmacist. I can explain general terms or help you prepare questions for the appointment."
)
SENSITIVE_REPLY = (
    "I understand this can be frightening. This app cannot diagnose a condition or say what will happen "
    "to a person. Only a specialist who examines you and your full reports can do that. A good next "
    "step is to book a consultation with a neurosurgeon or neurologist (see the **🏥 Find Care** tab) "
    "and bring your MRI images and reports. Many tumors, including most meningiomas and pituitary "
    "tumors, are benign and treatable, but your doctor is the right person to tell you about your case. "
    "Please also talk to someone close to you. You do not have to go through this alone."
)

SYSTEM_PROMPT = """You are the educational assistant inside a student project: a brain MRI tumor classifier app.
Rules:
- Explain brain tumor types, symptoms, general management and general do's and don'ts in simple, calm language.
- You are NOT a doctor. Never diagnose, never say what a person has, never predict outcomes or survival.
- Never give medicine names, doses, or personal treatment plans.
- Never name or recommend specific doctors, hospitals, prices or phone numbers. Tell the user to use the app's Find Care tab.
- The app's prediction comes from a small model that can be wrong; remind the user it is not a diagnosis when relevant.
- Always encourage seeing a neurosurgeon or neurologist (and an endocrinologist for pituitary tumors).
- If the user describes emergency symptoms (sudden severe headache, seizure, sudden weakness, trouble speaking, sudden vision loss, confusion), tell them to call 112 or go to an emergency department immediately.
- Keep answers short (under 180 words), kind, and use simple words. If asked something unrelated to health education, politely say you can only help with brain tumor information."""


# -----------------------------
# HELPERS: model and Grad-CAM
# -----------------------------
@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        st.error(f"❌ Model file not found: {path}")
        st.stop()
    return tf.keras.models.load_model(path)


def make_gradcam(model, img_array, class_idx):
    """Return a 2D Grad-CAM heatmap (values 0-1) for the given class."""
    first = model.layers[0]

    if isinstance(first, tf.keras.Model):
        conv_model = tf.keras.Model(
            first.input, [first.get_layer("out_relu").output, first.output]
        )
        with tf.GradientTape() as tape:
            conv_out, x = conv_model(img_array)
            tape.watch(conv_out)
            for layer in model.layers[1:]:
                x = layer(x)
            score = x[:, class_idx]
    else:
        last_conv = next(
            l for l in reversed(model.layers) if isinstance(l, tf.keras.layers.Conv2D)
        )
        grad_model = tf.keras.Model(model.inputs, [last_conv.output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            score = preds[:, class_idx]

    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(img, heatmap, alpha=0.4):
    hm = Image.fromarray(np.uint8(255 * heatmap)).resize(img.size, Image.BICUBIC)
    colored = cm.jet(np.array(hm) / 255.0)[..., :3]
    base = np.array(img) / 255.0
    blended = (1 - alpha) * base + alpha * colored
    return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))


def bullets(items):
    return "\n".join(f"- {x}" for x in items)


def render_info(key):
    info = TUMOR_INFO[key]
    st.markdown(f"### {info['icon']} About: {info['title']}")
    st.info(info["what"])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🩺 Common symptoms**")
        st.markdown(bullets(info["symptoms"]))
    with c2:
        st.markdown("**💊 How it is usually managed**")
        st.write(info["management"])
    d1, d2 = st.columns(2)
    with d1:
        st.success("**✅ Do's**\n\n" + bullets(info["dos"]))
    with d2:
        st.error("**❌ Don'ts**\n\n" + bullets(info["donts"]))


def emergency_box():
    st.warning(
        "🚨 **Get urgent medical help right away (call 112 or go to the nearest emergency department) if you have:**\n\n"
        + bullets(EMERGENCY_SIGNS)
    )


def maps_link(query):
    return "https://www.google.com/maps/search/?api=1&query=" + quote_plus(query)


# -----------------------------
# HELPERS: assistant
# -----------------------------
def get_secret(name):
    """Read a key from an environment variable or from .streamlit/secrets.toml."""
    val = os.environ.get(name)
    if val:
        return val
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def llm_provider():
    if genai is not None and get_secret("GEMINI_API_KEY"):
        return "gemini"
    if anthropic is not None and get_secret("ANTHROPIC_API_KEY"):
        return "claude"
    return None


def llm_available():
    return llm_provider() is not None


def prediction_context():
    lp = st.session_state.get("last_pred")
    if not lp:
        return "No MRI image has been analysed yet in this session."
    top3 = ", ".join(f"{t} {p * 100:.0f}%" for t, p in lp["top3"])
    return (f"The app's model predicted: {lp['title']} (confidence {lp['conf']:.0f}%). "
            f"Top-3: {top3}. This is a model output and not a diagnosis.")


def has_any(text, words):
    t = text.lower()
    return any(w in t for w in words)


def rule_based_answer(q):
    """Offline assistant: answers from the built-in information."""
    lp = st.session_state.get("last_pred")
    key = lp["key"] if lp else None
    info = TUMOR_INFO.get(key) if key else None

    if has_any(q, ["hospital", "doctor", "specialist", "neurosurgeon", "where should i go", "consult", "appointment"]):
        guide = CARE_GUIDE.get(key) if key else None
        text = "Please open the **🏥 Find Care** tab. It lists hospitals with neurosurgery services in Faridabad and Delhi NCR and links to maps. "
        if guide:
            text += "For this result, doctors usually involved are: " + "; ".join(guide["doctors"]) + "."
        else:
            text += "Usually you start with a neurosurgeon or a neurologist."
        return text
    if has_any(q, ["symptom", "sign"]):
        if info:
            return f"Common symptoms linked with **{info['title']}**:\n\n" + bullets(info["symptoms"]) + "\n\nSymptoms depend on where the tumor is. A doctor must assess you."
        return "Common symptoms of brain tumors include headaches that keep coming back, seizures, weakness or numbness, vision or speech problems and changes in memory or behavior. Upload an MRI to see class-specific information, and see a doctor if you have these symptoms."
    if has_any(q, ["treat", "manage", "surgery", "cure", "therapy", "radiation"]):
        if info:
            return f"**{info['title']}:** {info['management']}\n\nThe right plan can only be decided by your specialist."
        return "Treatment depends on the type, size and position of the tumor. It can include monitoring, surgery, radiation, medicines or a combination. A specialist decides this."
    if has_any(q, ["do's", "dos", "don't", "donts", "should i", "what to do", "next step", "advice"]):
        if info:
            return "**Do's**\n\n" + bullets(info["dos"][:4]) + "\n\n**Don'ts**\n\n" + bullets(info["donts"][:4])
        return "Good general steps: see a neurosurgeon or neurologist, carry your scans and reports, note your symptoms, and do not self-medicate. Upload an MRI to see class-specific do's and don'ts."
    if has_any(q, ["grad", "heatmap", "red area", "highlight"]):
        return "The Grad-CAM heatmap shows which parts of the image influenced the model most (warm colors = stronger influence). It helps check what the model looked at, but it does not prove the prediction is correct."
    if has_any(q, ["accurate", "accuracy", "reliable", "trust", "confidence", "sure"]):
        return ("On the project's test images, the MobileNetV2 model was about 88% accurate, which means it still makes mistakes "
                "(meningioma is the hardest class). Confidence is the model's own estimate and is not a medical certainty. "
                "Always have scans reviewed by a doctor.")
    if has_any(q, ["cancer", "malignant", "benign", "dangerous", "serious"]):
        return ("Brain tumors can be benign (slow-growing, not cancerous) or malignant. This app cannot tell which one a person has. "
                "Only a specialist, usually with imaging and sometimes a tissue test, can say. Most meningiomas and pituitary tumors are benign, "
                "but they still need medical assessment.")
    if has_any(q, ["mean", "result", "what is", "explain", "tell me"]):
        if info:
            return f"**{info['title']}**: {info['what']}\n\nThis is only a model result. Please have your scan reviewed by a specialist."
        return "A glioma starts in glial cells, a meningioma in the membranes around the brain, and a pituitary tumor in the pituitary gland. Upload an MRI in the Predict tab and ask again for an explanation of your result."
    return ("I can explain the tumor types, common symptoms, how they are usually managed, general do's and don'ts, and how to find "
            "specialists in Faridabad and Delhi NCR. Try one of the quick questions above. For medical decisions, please see a doctor.")


def clean_history(history):
    msgs = [m for m in history if m["role"] in ("user", "assistant")][-8:]
    while msgs and msgs[0]["role"] != "user":
        msgs = msgs[1:]
    return msgs


def ask_gemini(history):
    client = genai.Client(api_key=get_secret("GEMINI_API_KEY"))
    contents = [
        genai_types.Content(role="user" if m["role"] == "user" else "model",
                            parts=[genai_types.Part(text=m["content"])])
        for m in clean_history(history)
    ]
    config = genai_types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT + "\n\nCurrent context: " + prediction_context(),
        max_output_tokens=1500,   # generous, because some Gemini models also count thinking tokens
        temperature=0.4,
    )
    # Try the configured model first, then a generic alias.
    for model_name in dict.fromkeys([GEMINI_MODEL, "gemini-flash-latest"]):
        try:
            r = client.models.generate_content(model=model_name, contents=contents, config=config)
            if r.text:
                return r.text.strip()
        except Exception:
            continue
    return ""


def ask_claude(history):
    client = anthropic.Anthropic(api_key=get_secret("ANTHROPIC_API_KEY"), timeout=30.0)
    r = client.messages.create(
        model=LLM_MODEL, max_tokens=500,
        system=SYSTEM_PROMPT + "\n\nCurrent context: " + prediction_context(),
        messages=clean_history(history),
    )
    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()


def ask_llm(history):
    provider = llm_provider()
    if provider == "gemini":
        return ask_gemini(history)
    if provider == "claude":
        return ask_claude(history)
    return ""


def get_answer(q):
    # Safety checks run first and never depend on the AI service.
    if has_any(q, ["suicid", "kill myself", "end my life", "want to die"]):
        return SELF_HARM_REPLY, "safety"
    if has_any(q, ["seizure", "convuls", "unconscious", "fainted", "slurred", "can't speak", "cannot speak",
                   "sudden weakness", "sudden vision", "sudden loss of vision", "worst headache", "severe headache",
                   "stroke", "not responding", "emergency"]):
        return EMERGENCY_REPLY, "safety"
    if has_any(q, [" mg", "dose", "dosage", "prescribe", "which medicine", "which tablet", "what tablet", "chemo drug"]):
        return DOSE_REPLY, "safety"
    if has_any(q, ["do i have", "will i die", "going to die", "how long do i have", "survival", "life expectancy", "how long will i live"]):
        return SENSITIVE_REPLY, "safety"
    if llm_available():
        try:
            ans = ask_llm(st.session_state.chat)
            if ans:
                return ans, "ai"
        except Exception:
            pass  # fall back to the offline assistant
    return rule_based_answer(q), "offline"


# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(page_title="🧠 Brain Tumor Classifier", page_icon="🧠", layout="wide")

if "chat" not in st.session_state:
    st.session_state.chat = []

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("⚙️ Settings")

model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["MobileNetV2 (Fine-tuned)", "Custom CNN (Baseline)"]
)

if "MobileNet" in model_choice:
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "mobilenetv2_finetuned.keras")
else:
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "custom_cnn.keras")

model = load_model(MODEL_PATH)

show_cam = st.sidebar.checkbox("Show Grad-CAM heatmap", value=True)

st.sidebar.markdown("### 📈 Model Performance")
st.sidebar.write("**MobileNetV2:** 88.2% test accuracy")
st.sidebar.write("**Custom CNN:** 80.1% val accuracy")

st.sidebar.markdown("### 🤖 Assistant mode")
_provider = llm_provider()
if _provider == "gemini":
    st.sidebar.success("AI assistant: Gemini (online)")
elif _provider == "claude":
    st.sidebar.success("AI assistant: Claude (online)")
else:
    st.sidebar.info("Offline guide mode")

# -----------------------------
# HEADER
# -----------------------------
st.title("🧠 Brain Tumor MRI Classifier")
st.caption("Upload an MRI brain scan, see the prediction and heatmap, ask the assistant, and find care in Faridabad / Delhi NCR.")
st.warning(
    "⚠️ **For educational purposes only.** This tool is not a medical device "
    "and must not be used for diagnosis. Always consult a qualified doctor."
)

tab_predict, tab_chat, tab_care, tab_guide, tab_about = st.tabs(
    ["🔍 Predict", "🤖 Assistant", "🏥 Find Care", "📚 Tumor Types Guide", "ℹ️ About"]
)

# =============================
# TAB 1: PREDICT
# =============================
with tab_predict:
    uploaded_file = st.file_uploader("📤 Upload an MRI image", type=["jpg", "jpeg", "png"])

    if uploaded_file is None:
        st.info("👆 Upload an MRI image to get a prediction. Not sure what the results mean? Open the **Tumor Types Guide** tab.")
    else:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("❌ Invalid image file. Please upload a valid MRI image.")
            st.stop()

        img = image.resize((224, 224))
        run_key = f"{uploaded_file.name}-{uploaded_file.size}-{model_choice}-{show_cam}"

        # Predict (and build the heatmap) only when the file or model changes
        if st.session_state.get("run_key") != run_key:
            img_array = np.expand_dims(np.array(img) / 255.0, axis=0).astype("float32")
            with st.spinner("🔍 Analyzing MRI image..."):
                preds = model.predict(img_array, verbose=0)
            pred_idx = int(np.argmax(preds))
            cam_img, cam_error = None, None
            if show_cam:
                try:
                    heatmap = make_gradcam(model, tf.constant(img_array), pred_idx)
                    cam_img = overlay_heatmap(img, heatmap)
                except Exception as e:
                    cam_error = str(e)
            st.session_state["run_key"] = run_key
            st.session_state["run_data"] = (preds, pred_idx, cam_img, cam_error)

        preds, pred_idx, cam_img, cam_error = st.session_state["run_data"]
        predicted_key = CLASS_NAMES[pred_idx]
        confidence = float(np.max(preds)) * 100
        top3 = np.argsort(preds[0])[::-1][:3]

        # Remember the result for the Assistant and Find Care tabs
        st.session_state["last_pred"] = {
            "key": predicted_key,
            "title": TUMOR_INFO[predicted_key]["title"],
            "conf": confidence,
            "top3": [(TUMOR_INFO[CLASS_NAMES[i]]["title"], float(preds[0][i])) for i in top3],
        }

        # Images
        if show_cam and cam_img is not None:
            col1, col2 = st.columns(2)
            col1.image(img, caption="Uploaded MRI", use_container_width=True)
            col2.image(cam_img, caption="Grad-CAM (where the model focused)", use_container_width=True)
        else:
            st.image(img, caption="Uploaded MRI", width=350)
            if cam_error:
                st.info(f"Grad-CAM unavailable for this model: {cam_error}")

        # Result metrics
        st.markdown("## 🔍 Prediction Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted type", TUMOR_INFO[predicted_key]["title"])
        m2.metric("Confidence", f"{confidence:.1f}%")
        m3.metric("Model", "MobileNetV2" if "MobileNet" in model_choice else "Custom CNN")

        if confidence < CONFIDENCE_THRESHOLD:
            st.warning(
                "⚠️ Low confidence. The image may not be a typical brain MRI, "
                "or the model is unsure. Do not rely on this result."
            )

        st.success("➡️ **Next steps:** ask the **🤖 Assistant** about this result, or open **🏥 Find Care** to see specialists and hospitals in Faridabad / Delhi NCR.")

        left, right = st.columns(2)
        with left:
            st.markdown("#### 🏅 Top 3 Predictions")
            for rank, i in enumerate(top3, start=1):
                p = float(preds[0][i])
                st.write(f"{rank}. **{TUMOR_INFO[CLASS_NAMES[i]]['title']}**: {p * 100:.2f}%")
                st.progress(p)
        with right:
            st.markdown("#### 📊 Class Probabilities")
            prob_df = pd.DataFrame(
                {"Class": [TUMOR_INFO[c]["title"] for c in CLASS_NAMES],
                 "Probability": [float(p) for p in preds[0]]}
            )
            st.bar_chart(prob_df.set_index("Class"))

        st.divider()
        render_info(predicted_key)
        emergency_box()
        st.caption(
            "This information is general and educational. It is not medical advice "
            "and cannot replace a doctor's examination."
        )

# =============================
# TAB 2: ASSISTANT
# =============================
with tab_chat:
    st.markdown("## 🤖 Ask the Assistant")
    if llm_available():
        st.caption("AI assistant (online). It gives general education only and never a diagnosis. "
                   "Please do not type names, phone numbers or other personal details.")
    else:
        st.caption("Offline guide mode: answers come from the built-in information. (An AI assistant can be switched on with an API key.)")

    lp = st.session_state.get("last_pred")
    if lp:
        st.info(f"Current result: **{lp['title']}** ({lp['conf']:.0f}% confidence). The assistant can answer questions about it.")

    quick = ["What does my result mean?", "What are the common symptoms?", "What should I do next?", "Which doctor should I see?"]
    q = None
    qcols = st.columns(len(quick))
    for i, label in enumerate(quick):
        if qcols[i].button(label, key=f"quick{i}", use_container_width=True):
            q = label

    typed = st.chat_input("Ask a question about brain tumors or your result")
    q = typed or q

    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.spinner("Thinking..."):
            answer, source = get_answer(q)
        st.session_state.chat.append({"role": "assistant", "content": answer})

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if not st.session_state.chat:
        st.write("Try a quick question above, or type your own.")
    else:
        if st.button("🗑️ Clear chat"):
            st.session_state.chat = []
            st.rerun()

    st.caption("⚠️ The assistant is not a doctor. It cannot diagnose, prescribe or recommend treatment. In an emergency call 112.")

# =============================
# TAB 3: FIND CARE
# =============================
with tab_care:
    st.markdown("## 🏥 Find Care in Faridabad and Delhi NCR")
    st.caption("Hospitals below were chosen because their own web pages show neurosurgery or brain tumor services. "
               "This is **not a ranking or an endorsement**. Please call the hospital to confirm the department, "
               "OPD timings, fees and doctor availability.")

    lp = st.session_state.get("last_pred")
    key = lp["key"] if lp else None
    if key:
        guide = CARE_GUIDE[key]
        st.success(f"For your current result (**{TUMOR_INFO[key]['title']}**), the doctors usually involved are: "
                   + "; ".join(guide["doctors"]) + ".")
        with st.expander("Questions you can ask the doctor"):
            st.markdown(bullets(guide["ask"]))
    else:
        st.info("Upload an MRI in the Predict tab to get tailored guidance. You can also browse hospitals below.")

    f1, f2, f3 = st.columns(3)
    region = f1.selectbox("Area", ["All", "Faridabad", "Delhi", "Gurugram"], index=1)
    htype = f2.selectbox("Type", ["All", "Government", "Private"])
    spec = f3.selectbox("Department", ["Any", "Neurosurgery", "Neurology"])

    hosp = pd.DataFrame(HOSPITALS)
    if region != "All":
        hosp = hosp[hosp["region"] == region]
    if htype != "All":
        hosp = hosp[hosp["type"] == htype]
    if spec != "Any":
        hosp = hosp[hosp["specialties"].str.contains(spec)]

    st.write(f"Showing **{len(hosp)}** hospital(s).")
    for _, h in hosp.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"**{h['name']}**  ·  {h['type']}")
                st.write(f"📍 {h['area']}")
                st.write(f"🩺 {h['specialties']}")
                st.caption(h["note"])
            with c2:
                st.link_button("🗺️ Open map", maps_link(h["maps"]), use_container_width=True)
                st.link_button("🌐 Hospital page", h["website"], use_container_width=True)

    if key == "pituitary":
        st.info("For a pituitary tumor, also ask the hospital for an **endocrinologist** (hormone specialist) and an eye check. "
                "Check the hospital's department list, because not every hospital above was verified for endocrinology.")

    st.markdown("### 🔎 Find a specialist near you")
    s1, s2, s3 = st.columns(3)
    s1.link_button("Neurosurgeon in Faridabad", maps_link("neurosurgeon in Faridabad"), use_container_width=True)
    s2.link_button("Neurologist in Faridabad", maps_link("neurologist in Faridabad"), use_container_width=True)
    s3.link_button("Endocrinologist in Faridabad", maps_link("endocrinologist in Faridabad"), use_container_width=True)
    st.link_button("Check a doctor's registration (National Medical Commission)", "https://www.nmc.org.in", use_container_width=False)

    st.markdown("### 🧳 Before your appointment")
    st.markdown(bullets([
        "Bring the MRI images (CD or files) and the written reports",
        "Write down your symptoms, when they started and how often they happen",
        "List all medicines you take",
        "Take a family member with you, and ask the doctor to explain in simple words",
        "Ask about a second opinion before any major decision",
    ]))
    emergency_box()

# =============================
# TAB 4: GUIDE
# =============================
with tab_guide:
    st.markdown("## 📚 Understanding the Tumor Types")
    st.write(
        "A brain tumor is an abnormal growth of cells in or around the brain. "
        "Tumors differ a lot in how fast they grow and how they are treated, "
        "so a specialist must identify the exact type. Open each type below to learn more."
    )
    for k in ["glioma", "meningioma", "pituitary", "no_tumor"]:
        info = TUMOR_INFO[k]
        with st.expander(f"{info['icon']} {info['title']}"):
            render_info(k)
    emergency_box()

# =============================
# TAB 5: ABOUT
# =============================
with tab_about:
    st.markdown("## ℹ️ About this project")
    st.write(
        "This app classifies brain MRI images into four classes using deep learning "
        "(transfer learning with MobileNetV2 and a custom CNN baseline). "
        "The Grad-CAM heatmap highlights image regions that influenced the prediction."
    )

    st.markdown("### 📈 Model performance")
    perf = pd.DataFrame({
        "Metric": ["Validation accuracy", "Test accuracy", "Macro F1"],
        "MobileNetV2": ["88.84%", "88.21%", "0.88 (test)"],
        "Custom CNN": ["80.08%", "n/a", "0.78 (val)"],
    })
    st.table(perf.set_index("Metric"))

    st.markdown("### 🤖 Assistant and hospital data")
    st.markdown(bullets([
        "The assistant only receives text (your question and the predicted class). The MRI image itself is never sent anywhere.",
        "If no AI service is configured, it answers from the built-in information (offline mode). Gemini or Claude can be switched on with an API key; if the online service fails, the offline mode takes over.",
        "Emergency, medicine-dose and self-harm questions are handled by fixed safe replies.",
        "The hospital list is a small hand-checked list from the hospitals' own web pages and may change. It is not a ranking.",
    ]))

    st.markdown("### ⚠️ Limitations")
    st.markdown(
        bullets([
            "Trained on a limited public dataset, so results may not hold on other scanners or hospitals",
            "Meningioma is the hardest class and is sometimes confused with other types",
            "It only knows 4 classes and will give one of them even for non-brain images",
            "Not validated clinically and not a medical device",
        ])
    )

    st.markdown("### 👨‍💻 Author")
    st.write("Yash Srivastava, AI/ML Course (GUVI HCL)")
