import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Health Assistant", page_icon="🫀")
st.title("🫀 Heart Health Assistant")
st.write("Chat with me to check your heart disease risk. I'll ask you a few questions one at a time.")

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("heart_disease_model.pkl")

model = load_model()

# Questions to ask, in order
QUESTIONS = [
    ("age", "What is your age?"),
    ("sex", "What is your sex? (Male/Female)"),
    ("cp", "What type of chest pain do you have?\n0 = typical angina\n1 = atypical angina\n2 = non-anginal\n3 = asymptomatic\n(Enter 0, 1, 2, or 3)"),
    ("trestbps", "What is your resting blood pressure? (e.g. 120)"),
    ("chol", "What is your cholesterol level? (e.g. 200)"),
    ("fbs", "Is your fasting blood sugar greater than 120 mg/dl? (Yes/No)"),
    ("restecg", "What was your resting ECG result? (Enter 0, 1, or 2)"),
    ("thalch", "What is your maximum heart rate achieved? (e.g. 150)"),
    ("exang", "Do you experience exercise-induced chest pain (angina)? (Yes/No)"),
    ("oldpeak", "What is your ST depression value (oldpeak)? (e.g. 1.5)"),
]

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Type anything to start your heart health check-up."}
    ]
if "step" not in st.session_state:
    st.session_state.step = -1  # -1 means not started yet
if "answers" not in st.session_state:
    st.session_state.answers = {}


def parse_answer(key, text):
    text = text.strip().lower()
    if key == "sex":
        return 1 if text.startswith("m") else 0
    if key in ("fbs", "exang"):
        return 1 if text.startswith("y") else 0
    if key in ("age", "cp", "restecg"):
        return int(float(text))
    return float(text)


def predict(answers):
    input_data = pd.DataFrame([[
        answers["age"], answers["sex"], answers["cp"], answers["trestbps"],
        answers["chol"], answers["fbs"], answers["restecg"], answers["thalch"],
        answers["exang"], answers["oldpeak"]
    ]], columns=["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalch", "exang", "oldpeak"])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        return (f"⚠️ Based on what you've told me, there may be a risk of heart disease.\n\n"
                f"**Estimated risk probability:** {probability*100:.1f}%\n\n"
                f"Please consult a doctor for a proper checkup. This is not a medical diagnosis.")
    else:
        return (f"✅ Based on what you've told me, no significant heart disease risk was detected.\n\n"
                f"**Estimated risk probability:** {probability*100:.1f}%\n\n"
                f"Keep maintaining a healthy lifestyle! This is not a medical diagnosis.")


# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Type your answer here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    step = st.session_state.step

    # Save previous answer if we're mid-questionnaire
    if step >= 0:
        prev_key = QUESTIONS[step][0]
        try:
            st.session_state.answers[prev_key] = parse_answer(prev_key, user_input)
        except ValueError:
            reply = "That doesn't look like a valid answer. " + QUESTIONS[step][1]
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()

    step += 1
    st.session_state.step = step

    if step < len(QUESTIONS):
        reply = QUESTIONS[step][1]
    else:
        reply = predict(st.session_state.answers) + "\n\nType anything to start a new check-up."
        st.session_state.step = -1
        st.session_state.answers = {}

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
