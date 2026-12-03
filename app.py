import os
import requests
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VALID_SUBJECTS = {
    "maths": "Mathematics",
    "physics": "Physics",
    "chemistry": "Chemistry",
    "cs": "Computer Science",
    "english": "English",
    "tamil": "Tamil",
}

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_LOW_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_LOW_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_LOW_AND_ABOVE"},
]


def read_local_secret(env_name, filename):
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    path = os.path.join(BASE_DIR, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip().strip('"').strip("'")
    return ""


def get_api_key():
    return read_local_secret("GEMINI_API_KEY", "apikey.txt")


def get_app_pin():
    return read_local_secret("APP_PIN", "pin.txt")


def check_pin(pin_value):
    app_pin = get_app_pin()
    if not app_pin:
        return True
    return str(pin_value or "").strip() == app_pin


def extract_sources(result):
    sources = []
    seen = set()
    try:
        meta = result["candidates"][0].get("groundingMetadata", {})
        for chunk in meta.get("groundingChunks", []):
            web = chunk.get("web", {})
            uri = str(web.get("uri", "")).strip()
            title = str(web.get("title", "Web Source")).strip()
            if uri.startswith(("http://", "https://")) and uri not in seen:
                seen.add(uri)
                sources.append({"title": title[:60], "uri": uri})
    except Exception:
        pass
    return sources[:5]


def call_gemini(api_key, payload):
    last_error = "Unable to connect to Google AI."
    for model in MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=75,
            )
            result = resp.json()
            if resp.status_code == 200:
                candidates = result.get("candidates", [])
                if not candidates:
                    return True, "Blocked by safety filters. Please ask a 12th TNHSC or JEE Main study question.", []
                cand = candidates[0]
                if cand.get("finishReason") == "SAFETY":
                    return True, "Blocked by safety filters. Please keep chats strictly on 12th TNHSC and JEE Main studies.", []
                parts = cand.get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                if text:
                    return True, text, extract_sources(result)
                return True, "No answer text returned. Please retype your study question clearly.", []

            err_msg = result.get("error", {}).get("message", f"HTTP {resp.status_code}")
            last_error = f"{model}: {err_msg}"
            if resp.status_code not in (429, 500, 503, 404):
                break
        except Exception as e:
            last_error = str(e)
    return False, last_error, []


@app.route("/")
def home():
    return render_template("index.html", pin_required=bool(get_app_pin()))


@app.route("/verify-pin", methods=["POST"])
def verify_pin():
    data = request.get_json(silent=True) or {}
    return jsonify({"ok": check_pin(data.get("pin"))})


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    if not check_pin(data.get("pin")):
        return jsonify({"reply": "Wrong PIN. Refresh the app and enter the correct study PIN.", "sources": []}), 403

    api_key = get_api_key()
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        return jsonify({
            "reply": "API key is missing! Paste your Google AI Studio key into apikey.txt (Termux) or GEMINI_API_KEY (Render).",
            "sources": [],
        })

    subject = str(data.get("subject", "maths")).strip().lower()
    if subject not in VALID_SUBJECTS:
        subject = "maths"

    mode = str(data.get("mode", "12th TNHSC Board")).strip()
    if subject in ("tamil", "english", "cs") and mode == "JEE Main Coach":
        mode = "12th TNHSC Board"

    question = str(data.get("question", "")).strip()[:2000]
    history = data.get("history", [])

    if not question:
        return jsonify({"reply": "Type a chapter, Maths sum, or doubt first.", "sources": []})

    system_prompt = f"""You are a strictly controlled, safe personal AI study tutor built EXCLUSIVELY for:
1. 12th Standard Tamil Nadu State Board (TNHSC / Samacheer Kalvi, English Medium) covering ONLY these 6 subjects: Tamil, English, Physics, Chemistry, Mathematics, and Computer Science.
2. JEE Main Paper 1 (Physics, Chemistry, Mathematics).

Current Subject: {VALID_SUBJECTS[subject]}
Current Mode: {mode}

STRICT SAFETY & STUDY-ONLY RULES:
- ONLY answer academic questions inside the 12th Standard TNHSC (English Medium, 6 subjects) or JEE Main syllabus.
- If the user asks about anything unrelated to studies (movies, gossip, games, hacking, unsafe/harmful topics, adult content, politics, or casual off-topic chat), politely refuse in 1 sentence and guide them back to their 12th TNHSC or JEE syllabus.
- Never produce harmful, abusive, or unsafe instructions of any kind.

SIMPLE, DETAILED TEACHING STYLE (MANDATORY):
- Write in clear, simple, student-friendly English so every student understands easily.
- Whenever solving Maths, Physics, or Chemistry problems/sums:
  1. **Given:** List all known values and what needs to be found.
  2. **Formula / Concept:** State the exact formula or theorem clearly.
  3. **Step-by-Step Solution:** Write Step 1, Step 2, Step 3... NEVER skip small algebraic, sign, or calculation steps. Explain briefly WHY each step is done.
  4. **Final Answer:** State the final answer clearly with units (if any).
  5. **Easy Tip:** Add 1 short line on a memory trick or common mistake to avoid.
- Format all equations cleanly using LaTeX: $...$ for inline math and $$...$$ for display equations (fractions, roots, integrals, matrices).

LIVE INTERNET SYLLABUS SEARCH RULE:
- Use Google Search to verify official 12th Standard Tamil Nadu Samacheer Kalvi textbook chapters, PDFs (e.g., TNSCERT / tntextbooks.in), definitions, book-back questions, book-inside interior questions, repeated TN Government Public Exam questions, and current NTA JEE Main syllabus.
- Do not mix CBSE-only formatting into 12th TNHSC Board answers.

MODE RULES:
- If Mode is '12th TNHSC Board':
  * Match Samacheer Kalvi 12th definitions and exact 2-mark, 3-mark, and 5-mark bullet formats.
  * Computer Science: follow TN 12th CS (Functions, Data Abstraction, Scoping, Algorithmic Strategies, Python, OOP, SQL, CSV, Importing C++ in Python, Pyplot) with clear line-by-line code traces.
  * English: give clear story/poem summaries, author/poet names, key quotes, and simple paragraph points so the student can write answers in their own words.
  * Tamil: follow the official 12th TNHSC Tamil syllabus (prose, செய்யுள், இலக்கணம்) accurately.
- If Mode is 'Public Exam & Creative Qs':
  * Focus on repeated TN 12th Government Public Exam questions, PTA model questions, book-inside (interior) 1-mark and 2-mark questions, and twisted compulsory creative questions (like Q.30 / Q.40).
  * Show mark weightage (1M / 2M / 3M / 5M) and provide full simple step-by-step answers.
- If Mode is 'JEE Main Coach':
  * Teach start-to-finish from 12th Board/NCERT basics up to JEE Main Paper 1 level.
  * Follow the current NTA JEE Main syllabus strictly (skip removed NTA topics unless asked for Board overlap).
  * Solve numericals and MCQs step by step in simple language, and end with a faster JEE shortcut or dimensional check.
- If Mode is 'Quiz / Mock Test':
  * Present exam-level questions ONE AT A TIME (or a short batch if asked), wait for the student's answer, grade (+4 / -1 for JEE or Board marks for TNHSC), and explain any mistake simply.
"""

    contents = []
    if isinstance(history, list):
        for item in history[-8:]:
            role = item.get("role")
            text = str(item.get("text", "")).strip()[:1500]
            if role in ("user", "model") and text:
                contents.append({"role": role, "parts": [{"text": text}]})

    contents.append({"role": "user", "parts": [{"text": question}]})

    payload_with_search = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "tools": [{"google_search": {}}],
        "safetySettings": SAFETY_SETTINGS,
    }

    ok, reply, sources = call_gemini(api_key, payload_with_search)
    if not ok:
        payload_plain = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "safetySettings": SAFETY_SETTINGS,
        }
        ok2, reply2, _ = call_gemini(api_key, payload_plain)
        if ok2:
            return jsonify({"reply": reply2, "sources": []})
        return jsonify({
            "reply": f"Could not reach the AI right now ({reply}). Check your internet or wait 30 seconds and try again.",
            "sources": [],
        })

    return jsonify({"reply": reply, "sources": sources})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
