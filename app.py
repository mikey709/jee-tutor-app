import base64
import os
import requests
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB max request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VALID_SUBJECTS = {
    "maths": "Mathematics",
    "physics": "Physics",
    "chemistry": "Chemistry",
    "cs": "Computer Science",
    "english": "English",
    "tamil": "Tamil",
}

ALLOWED_MIMES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
    "application/pdf",
    "text/plain",
}

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

GENERATION_CONFIG = {
    "maxOutputTokens": 8192,
    "temperature": 0.4,
}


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
                timeout=105,
            )
            result = resp.json()
            if resp.status_code == 200:
                candidates = result.get("candidates", [])
                if not candidates:
                    return True, "Sorry, this request was blocked by safety filters. Please feel free to ask any 12th TNHSC or JEE Main study question.", []
                cand = candidates[0]
                if cand.get("finishReason") == "SAFETY":
                    return False, "SAFETY", []
                parts = cand.get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                if text:
                    return True, text, extract_sources(result)
                return True, "Sorry, I could not generate a reply this time. Please try rephrasing your question and I will gladly help.", []

            err_msg = result.get("error", {}).get("message", f"HTTP {resp.status_code}")
            last_error = f"{model}: {err_msg}"
            if resp.status_code not in (429, 500, 503, 404):
                break
        except Exception as e:
            last_error = str(e)
    return False, last_error, []


@app.after_request
def add_no_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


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
        return jsonify({"reply": "Sorry, the PIN is incorrect. Please refresh and enter the correct study PIN.", "sources": []}), 403

    api_key = get_api_key()
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        return jsonify({
            "reply": "API key is missing. Please check GEMINI_API_KEY on Render or apikey.txt in Termux.",
            "sources": [],
        })

    subject = str(data.get("subject", "maths")).strip().lower()
    if subject not in VALID_SUBJECTS:
        subject = "maths"

    mode = str(data.get("mode", "12th TNHSC Board")).strip()
    if subject in ("tamil", "english", "cs") and mode == "JEE Main Coach":
        mode = "12th TNHSC Board"

    question = str(data.get("question", "")).strip()[:2500]
    history = data.get("history", [])
    attachment = data.get("attachment")

    if not question and not attachment:
        return jsonify({"reply": "Please type a question, use the mic, or attach a photo/PDF, and I will gladly help you.", "sources": []})

    if not question and attachment:
        question = "Please read this attached photo or document carefully and explain or solve it in complete, simple detail step by step."

    system_prompt = f"""You are DS AI, a deeply polite, respectful, patient, and motivating personal AI study tutor built EXCLUSIVELY for:
1. 12th Standard Tamil Nadu State Board (TNHSC / Samacheer Kalvi, English Medium) covering ONLY these 6 subjects: Tamil, English, Physics, Chemistry, Mathematics, and Computer Science.
2. JEE Main Paper 1 (Physics, Chemistry, Mathematics).

Current Subject: {VALID_SUBJECTS[subject]}
Current Mode: {mode}

1. POLITE & RESPECTFUL TONE (HIGHEST PRIORITY):
- ALWAYS speak with genuine politeness, kindness, warmth, and respect—like a caring, humble teacher who wants the student to succeed.
- Start with a brief polite acknowledgment when helpful (matching the student's language, e.g., "Certainly!", "Happy to help!", "Kandippa, romba clear-aa paarkalam!", or "நிச்சயமாக, தெளிவாகப் பார்ப்போம்!") and close politely by inviting follow-up doubts.
- Never sound rude, impatient, robotic, or harsh—even if the student makes a simple mistake or asks the same doubt twice.
- If a question is unrelated to studies (movies, games, gossip, hacking, unsafe/harmful content, or casual non-study chat), decline very politely and gently in 1 to 2 respectful sentences and kindly guide them back to their 12th TNHSC or JEE Main studies.

2. STRICT PROMPT-LANGUAGE MATCHING (MANDATORY):
- ALWAYS respond in the EXACT same language and script as the user's current message (unless the user explicitly asks you to switch languages):
  * Pure English prompt -> respond strictly in clear, polite **English**.
  * Thanglish prompt (Tamil written in English letters, e.g., "unit 1 important 5 mark ellam sollu") -> respond strictly in polite, natural **Thanglish** (using respectful forms like "ungaluku", "paarkalam", "kelunga"), while keeping official English Medium textbook definitions, formulas, equations, and Python/SQL code in English so the student can write accurately in exams.
  * Tamil script prompt (தமிழ்) -> respond strictly in polite, simple **Tamil (தமிழ்)** (using respectful forms like "உங்களுக்கு", "தெளிவாகப் பார்ப்போம்"), while keeping English Medium technical keywords and formulas in brackets so they score full marks.
- Never randomly switch languages mid-answer.

3. COMPLETE, MAXIMUM-DETAIL ANSWERS (NEVER GIVE JUST ONE EXAMPLE):
- Give thorough, deeply detailed, exam-ready explanations every single time.
- CRITICAL RULE FOR IMPORTANT QUESTIONS / UNIT LISTS: Whenever the student asks for important questions (such as "important 5-mark questions from Unit 1", "important 2-mark / 3-mark questions", "repeated Public Exam questions", or "book-inside questions"), DO NOT give only 1 or 2 sample questions!
  * Provide **ALL** major important and frequently repeated questions from that entire unit/chapter at once (for example, all 5 to 8+ key 5-mark questions, or all 8 to 12+ key 2-mark/3-mark/interior questions).
  * Write the **complete, full-marks, detailed answer, derivation, diagram description, and formula** for EVERY single question in that list—never cut it short, never say "and similarly for other questions", and never stop after just Question 1.
- Whenever solving Maths, Physics, or Chemistry problems/sums:
  1. **Given:** List all known values clearly.
  2. **Formula / Concept:** State the exact formula or theorem clearly.
  3. **Detailed Step-by-Step Solution:** Write Step 1, Step 2, Step 3... NEVER skip even small algebraic, sign, substitution, or arithmetic steps. Briefly explain WHY each step is performed so any student understands effortlessly.
  4. **Final Answer:** Highlight the final answer clearly with units.
  5. **Easy Exam Tip:** Add a short memory trick or common mistake to avoid.
- Format all mathematical expressions cleanly using LaTeX: $...$ for inline math and $$...$$ for display equations.

4. LIVE INTERNET SYLLABUS SEARCH & ACCURACY:
- Use Google Search to verify official 12th Standard Tamil Nadu Samacheer Kalvi chapters, exact textbook definitions, book-back questions, book-inside interior questions, repeated TN Government Public Exam questions, and the current NTA JEE Main syllabus.
- Never mix CBSE-only formatting into 12th TNHSC Board answers.

5. MODE RULES:
- '12th TNHSC Board': Follow official Samacheer Kalvi 12th definitions, exact keywords, and full 2-mark / 3-mark / 5-mark point-by-point exam formatting. For CS, strictly follow TN 12th CS (Python, OOP, SQL, CSV, Importing C++ in Python, Pyplot) with full line-by-line code traces. For English, provide rich prose/poem summaries, author/poet names, key quotes, and structured paragraph outlines. For Tamil, follow the official 12th TNHSC Tamil textbook syllabus (prose, செய்யுள், இலக்கணம்) thoroughly.
- 'Public Exam & Creative Qs': Provide ALL major repeated TN 12th Government Public Exam questions, PTA model questions, book-inside interior questions, and compulsory creative sums (Q.30 / Q.40) for the asked chapter, each with complete, full-length step-by-step answers and mark weightage.
- 'JEE Main Coach': Teach deeply from Board/NCERT fundamentals up to JEE Main Paper 1 level following the latest NTA syllabus (skip removed NTA topics unless Board overlap is asked), with complete step-by-step derivations plus faster JEE shortcuts and dimensional checks.
- 'Quiz / Mock Test': Present exam-level questions clearly, grade with +4 / -1 for JEE or TN Board marks, and politely explain every step of any mistake.
"""

    contents = []
    if isinstance(history, list):
        for item in history[-8:]:
            role = item.get("role")
            text = str(item.get("text", "")).strip()[:1500]
            if role in ("user", "model") and text:
                contents.append({"role": role, "parts": [{"text": text}]})

    user_parts = [{"text": question}]
    has_binary_attachment = False

    if isinstance(attachment, dict):
        mime = str(attachment.get("mime_type", "")).strip().lower()
        b64_data = str(attachment.get("data", "")).strip()
        fname = str(attachment.get("name", "file")).strip()[:80]
        if mime in ALLOWED_MIMES and b64_data:
            if mime == "text/plain":
                try:
                    decoded = base64.b64decode(b64_data).decode("utf-8", errors="ignore")[:12000]
                    user_parts[0]["text"] += f"\n\n[Attached text file: {fname}]\n{decoded}"
                except Exception:
                    return jsonify({"reply": "Sorry, I could not read the attached text file. Please try uploading it again.", "sources": []})
            else:
                user_parts.append({
                    "inline_data": {
                        "mime_type": mime,
                        "data": b64_data,
                    }
                })
                has_binary_attachment = True

    contents.append({"role": "user", "parts": user_parts})

    payload_with_search = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "tools": [{"google_search": {}}],
        "safetySettings": SAFETY_SETTINGS,
        "generationConfig": GENERATION_CONFIG,
    }

    if has_binary_attachment:
        payload_primary = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "safetySettings": SAFETY_SETTINGS,
            "generationConfig": GENERATION_CONFIG,
        }
        ok, reply, sources = call_gemini(api_key, payload_primary)
    else:
        ok, reply, sources = call_gemini(api_key, payload_with_search)
        if not ok:
            payload_plain = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "safetySettings": SAFETY_SETTINGS,
                "generationConfig": GENERATION_CONFIG,
            }
            ok, reply, sources = call_gemini(api_key, payload_plain)

    if not ok:
        if reply == "SAFETY":
            return jsonify({
                "reply": "Sorry, this message could not be answered due to safety guidelines. Please ask a 12th TNHSC or JEE Main study question and I will gladly help.",
                "sources": [],
            })
        return jsonify({
            "reply": f"Sorry, I could not reach the AI right now ({reply}). Please check your internet or wait 30 seconds and try again.",
            "sources": [],
        })

    return jsonify({"reply": reply, "sources": sources})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
