from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import re
from transformers import GPT2LMHeadModel, GPT2Tokenizer

app = Flask(__name__)

# ------------------------------
# Load Disease Prediction Model
# ------------------------------
model = None
label_encoder = None

try:
    loaded = joblib.load("disease_predictor.pkl")

    if isinstance(loaded, tuple) and len(loaded) >= 2:
        model, label_encoder = loaded[0], loaded[1]
    else:
        model = loaded

    print("[INFO] Disease model loaded. Label encoder:", label_encoder is not None)

except Exception as e:
    print(f"[ERROR] Failed to load disease_predictor.pkl: {e}")


# ------------------------------
# Symptom Features
# ------------------------------
FEATURES = [
    "fever","cough","sore_throat","runny_nose","sneezing",
    "headache","fatigue","chills","muscle_pain","joint_pain",
    "rash","abdominal_pain","diarrhea","vomiting","nausea",
    "loss_of_appetite","night_sweats","weight_loss","jaundice",
    "dark_urine","bloody_stool","confusion","stiff_neck",
    "swollen_glands","skin_lesions","itching","blisters",
    "ulcers","paralysis","bite_exposure"
]


# ------------------------------
# Synonyms Mapping
# ------------------------------
SYNONYMS = {
    "tired": "fatigue",
    "exhausted": "fatigue",
    "stomach pain": "abdominal_pain",
    "belly pain": "abdominal_pain",
    "stomach ache": "abdominal_pain",
    "throat pain": "sore_throat",
    "sore throat": "sore_throat",
    "running nose": "runny_nose",
    "muscle ache": "muscle_pain",
    "body ache": "muscle_pain",
    "joint ache": "joint_pain",
    "skin rash": "rash",
    "itchy": "itching",
    "itchiness": "itching",
    "vomit": "vomiting",
    "vomitting": "vomiting",
    "nauseous": "nausea",
    "nauseated": "nausea",
    "lost appetite": "loss_of_appetite",
    "loss of appetite": "loss_of_appetite",
    "night sweat": "night_sweats",
    "yellow skin": "jaundice",
    "yellow eyes": "jaundice",
    "lymph nodes": "swollen_glands",
    "swollen lymph nodes": "swollen_glands",
    "lesions": "skin_lesions",
    "blister": "blisters",
    "ulcer": "ulcers",
    "paralyzed": "paralysis",
    "bite": "bite_exposure"
}


# ------------------------------
# Load GPT-2
# ------------------------------
tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
chat_model = GPT2LMHeadModel.from_pretrained("distilgpt2")


# ------------------------------
# Regex patterns
# ------------------------------
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|yo|good (morning|afternoon|evening))\b", re.I)
BYE_RE = re.compile(r"^\s*(bye|goodbye|see you|see ya|take care|farewell)\b", re.I)


# ------------------------------
# Detect Symptoms
# ------------------------------
def detect_symptoms(text):

    text = text.lower()
    found = set()

    for f in FEATURES:

        if f in text.replace(" ", "_"):
            found.add(f)

        if f.replace("_", " ") in text:
            found.add(f)

    for phrase, canonical in SYNONYMS.items():

        if phrase in text:
            found.add(canonical)

    return found


# ------------------------------
# Predict Disease
# ------------------------------
def predict_disease_from_text(text):

    if model is None:
        return None, "Model not loaded"

    detected = sorted(list(detect_symptoms(text)))

    if not detected:
        return None, "no_symptoms"

    vector = [1 if f in detected else 0 for f in FEATURES]

    try:

        pred = model.predict([vector])[0]

        if label_encoder is not None:
            disease = label_encoder.inverse_transform([pred])[0]
        else:
            disease = str(pred)

        return {"disease": disease, "symptoms": detected}, None

    except Exception as e:

        return None, f"prediction_error: {e}"


# ------------------------------
# GPT Reply
# ------------------------------
def gpt_reply(user_message):

    if GREETING_RE.match(user_message):
        return "Hello! I’m Medi AI. Tell me your symptoms like fever or headache."

    prompt = f"User: {user_message}\nAssistant (one helpful sentence):"

    inputs = tokenizer.encode(prompt, return_tensors="pt")

    outputs = chat_model.generate(
        inputs,
        max_new_tokens=60,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        pad_token_id=tokenizer.eos_token_id
    )

    generated = outputs[0][inputs.shape[-1]:]

    text = tokenizer.decode(generated, skip_special_tokens=True).strip()

    sentence = re.split(r"(?<=[.!?])\s", text)[0].strip()

    if not sentence:
        sentence = "Please describe your symptoms so I can help."

    if not sentence.endswith(('.', '!', '?')):
        sentence += "."

    return sentence


# ------------------------------
# Routes
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():

    msg = (request.json or {}).get("message", "").strip()

    if not msg:
        return jsonify({"response": "Please type a message."})

    trimmed = msg.strip()

    if BYE_RE.match(trimmed):
        return jsonify({"response": "Goodbye! Take care."})

    greeting_match = GREETING_RE.match(trimmed)

    # Try disease prediction
    result, err = predict_disease_from_text(msg)

    if err is None and result:

        symptoms_str = ", ".join(result["symptoms"])
        disease = result["disease"]

        reply = f"Based on your symptoms ({symptoms_str}), you may have {disease}. Please consult a healthcare professional."

        return jsonify({"response": reply})


    # If no symptoms detected
    if err == "no_symptoms":

        if greeting_match and len(trimmed.split()) <= 6:
            greet_text = greeting_match.group(0).strip().capitalize()
            return jsonify({"response": f"{greet_text}! I’m Medi AI — tell me your symptoms."})

        if not re.search(r"[a-zA-Z]{3,}", msg):
            return jsonify({"response": "Please type a meaningful message."})

        # GPT response
        return jsonify({"response": gpt_reply(msg)})


    if err and err.startswith("prediction_error"):
        return jsonify({"response": "⚠️ I couldn't process those symptoms. Try again."})

    return jsonify({"response": gpt_reply(msg)})


# ------------------------------
# Run Server
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True)