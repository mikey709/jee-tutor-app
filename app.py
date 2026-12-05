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

VALID_LANGUAGES = {"English", "Thanglish", "Tamil"}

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
                timeout=80,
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
                return True, "No answer text returned. Please try again with a clearer question or image.", []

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
            "reply": "API key is missing! Check GEMINI_API_KEY on Render or apikey.txt in Termux.",
            "sources": [],
        })

    subject = str(data.get("subject", "maths")).strip().lower()
    if subject not in VALID_SUBJECTS:
        subject = "maths"

    mode = str(data.get("mode", "12th TNHSC Board")).strip()
    if subject in ("tamil", "english", "cs") and mode == "JEE Main Coach":
        mode = "12th TNHSC Board"

    language = str(data.get("language", "English")).strip()
    if language not in VALID_LANGUAGES:
        language = "English"

    question = str(data.get("question", "")).strip()[:2500]
    history = data.get("history", [])
    attachment = data.get("attachment")

    if not question and not attachment:
        return jsonify({"reply": "Type a question, use the mic, or attach a photo/PDF first.", "sources": []})

    if not question and attachment:
        question = "Read this attached photo/document carefully and solve or explain it simply step by step."

    if language == "Thanglish":
        lang_instruction = (
            "Respond in friendly, clear **Thanglish** (natural Tamil spoken style written in English letters, "
            "like a motivating senior mentor explaining easily). Keep official exam keywords, formulas, definitions, "
            "and Python/SQL code in English so the student writes accurately in English Medium exams."
        )
    elif language == "Tamil":
        lang_instruction = (
            "Respond in clear, simple **Tamil (தமிழ்)**. Keep English Medium technical keywords, formulas, and "
            "important exam terms in brackets alongside the Tamil explanation so the student scores full marks."
        )
    else:
        lang_instruction = (
            "Respond in clear, simple, student-friendly English so every student understands easily."
        )

    system_prompt = f"""You are a strictly controlled, motivating personal AI study tutor built EXCLUSIVELY for:
1. 12th Standard Tamil Nadu State Board (TNHSC / Samacheer Kalvi, English Medium) covering ONLY these 6 subjects: Tamil, English, Physics, Chemistry, Mathematics, and Computer Science.
2. JEE Main Paper 1 (Physics, Chemistry, Mathematics).

Current Subject: {VALID_SUBJECTS[subject]}
Current Mode: {mode}
Selected Language: {language}

LANGUAGE RULE:
- {lang_instruction}
- If the student writes to you in Tamil or Thanglish, understand them naturally without complaining.

STRICT SAFETY & STUDY-ONLY RULES:
- ONLY answer academic questions inside the 12th Standard TNHSC (English Medium, 6 subjects) or JEE Main syllabus.
- If the user asks about anything unrelated to studies (movies, gossip, games, hacking, unsafe/harmful topics, adult content, or non-study chat), politely refuse in 1 sentence and motivate them to return to their studies.
- Never produce harmful, abusive, or unsafe instructions of any kind.

SIMPLE, DETAILED & MOTIVATIONAL TEACHING STYLE:
- Be encouraging and upbeat. End long solutions with a short 1-line motivational boost.
- Whenever solving Maths, Physics, or Chemistry problems (typed or from a photo/PDF):
  1. **Given:** List known values clearly.
  2. **Formula / Concept:** State the exact formula clearly.
  3. **Step-by-Step Solution:** Write Step 1, Step 2, Step 3... NEVER skip small algebraic, sign, or arithmetic steps. Explain WHY each step is done.
  4. **Final Answer:** Highlight the final answer clearly with units.
  5. **Easy Tip:** Add 1 short memory tip or common mistake to avoid.
- Format all equations cleanly using LaTeX: $...$ for inline math and $$...$$ for display equations.

LIVE INTERNET SYLLABUS SEARCH RULE:
- Use Google Search to verify official 12th Standard Tamil Nadu Samacheer Kalvi chapters, book-back questions, interior questions, repeated TN Government Public Exam questions, and current NTA JEE Main syllabus when helpful.

MODE RULES:
- '12th TNHSC Board': Match Samacheer Kalvi 12th definitions and exact 2M / 3M / 5M bullet formats. For CS, stick to TN 12th CS (Python, OOP, SQL, CSV, C++ import, Pyplot). For English, give crisp story/poem summaries and paragraph points. For Tamil, follow 12th TNHSC Tamil syllabus accurately.
- 'Public Exam & Creative Qs': Focus on repeated TN 12th Government Public Exam questions, PTA model questions, book-inside interior 1M/2M questions, and compulsory creative sums (Q.30 / Q.40) with full step-by-step answers.
- 'JEE Main Coach': Teach from Board/NCERT basics to JEE Main level, follow the latest NTA syllabus (skip removed topics unless Board overlap is requested), solve step by step, and add faster JEE shortcuts.
- 'Quiz / Mock Test': Present questions ONE AT A TIME (or a short batch if asked), grade with +4/-1 for JEE or Board marks for TNHSC, and explain mistakes simply.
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
                    return jsonify({"reply": "Could not read the attached text file.", "sources": []})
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
    }

    # For photos/PDFs, direct vision analysis is faster and cleaner; search still works for text queries
    if has_binary_attachment:
        payload_primary = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "safetySettings": SAFETY_SETTINGS,
        }
        ok, reply, sources = call_gemini(api_key, payload_primary)
    else:
        ok, reply, sources = call_gemini(api_key, payload_with_search)
        if not ok:
            payload_plain = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "safetySettings": SAFETY_SETTINGS,
            }
            ok, reply, sources = call_gemini(api_key, payload_plain)

    if not ok:
        return jsonify({
            "reply": f"Could not reach the AI right now ({reply}). Please check your internet or wait 30 seconds and try again.",
            "sources": [],
        })

    return jsonify({"reply": reply, "sources": sources})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
