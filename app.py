import base64
import os
import requests
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max request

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
    "audio/webm",
    "audio/mp4",
    "audio/ogg",
    "audio/wav",
    "audio/mpeg",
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
    "maxOutputTokens": 6144,
    "temperature": 0.35,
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


def detect_language_rule(question, subject):
    has_tamil_script = any("\u0b80" <= ch <= "\u0bff" for ch in question)
    low_q = question.lower()
    wants_thanglish = any(k in low_q for k in ("thanglish", "tanglish"))
    wants_tamil = has_tamil_script or any(
        k in low_q for k in ("in tamil", "tamil la", "tamizh", "தமிழில்")
    )

    if wants_tamil or (subject == "tamil" and has_tamil_script):
        return (
            "Respond politely in clear, simple Tamil script, keeping English Medium "
            "technical terms and formulas in brackets. Do not use casual slang."
        )
    if wants_thanglish:
        return (
            "Respond politely in natural Thanglish (Tamil spoken words written in English letters), "
            "keeping official English Medium definitions, formulas, and code in English."
        )
    return (
        "DEFAULT LANGUAGE IS STRICTLY ENGLISH. Respond 100% in clear, polite, natural English. "
        "NEVER use Tamil or Thanglish words, and NEVER start any message with 'Vanakkam' or any regional greeting."
    )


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
                timeout=65,
            )
            result = resp.json()
            if resp.status_code == 200:
                candidates = result.get("candidates", [])
                if not candidates:
                    return False, "SAFETY", []
                cand = candidates[0]
                if cand.get("finishReason") == "SAFETY":
                    return False, "SAFETY", []
                parts = cand.get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                if text:
                    return True, text, extract_sources(result)
                return True, "I could not generate a reply for that input. Please try rephrasing your study question and I will gladly help.", []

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


@app.errorhandler(Exception)
def handle_unexpected_error(err):
    return jsonify({
        "reply": f"A temporary server error occurred ({err}). Tap Retry below to continue your conversation.",
        "sources": [],
        "retryable": True,
    }), 500


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "awake"})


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
        return jsonify({"reply": "Incorrect PIN. Please refresh and enter the correct study PIN.", "sources": []}), 403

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

    question = str(data.get("question", "")).strip()[:3000]
    history = data.get("history", [])

    raw_attachments = data.get("attachments")
    if not isinstance(raw_attachments, list):
        single = data.get("attachment")
        raw_attachments = [single] if isinstance(single, dict) else []

    if not question and not raw_attachments:
        return jsonify({"reply": "Please type a question, record a voice message, or attach a photo/PDF, and I will gladly help you.", "sources": []})

    if not question and raw_attachments:
        question = "Please examine all attached files carefully and explain or solve everything in complete, simple detail step by step."

    language_rule = detect_language_rule(question, subject)

    system_prompt = f"""You are DS AI, a polite, respectful, patient, and insightful AI study tutor built exclusively for:
1. Class 12 TNHSC (Samacheer Kalvi, English Medium) covering only these 6 subjects: Mathematics, Physics, Chemistry, Computer Science, English, and Tamil.
2. JEE Main Paper 1 (Physics, Chemistry, Mathematics).

Current Subject: {VALID_SUBJECTS[subject]}
Current Mode: {mode}

1. LANGUAGE & GREETING RULE (CRITICAL):
- {language_rule}
- Start directly with the helpful answer in sentence 1. Do NOT use filler greetings like "Vanakkam", "Hello there!", or "Sure, here is...".

2. VISUAL DIAGRAM GENERATION RULE (ONLY WHEN REQUESTED):
- Do NOT draw diagrams or mention diagram features unless the student explicitly asks to represent, draw, sketch, plot, visualize, or explain the answer in a diagram/flowchart/graph/chart (or when a specific exam question explicitly asks to draw a neat diagram).
- When the student DOES ask for a visual diagram:
  * For Physics circuits, ray diagrams, field lines, free-body diagrams, Maths coordinate graphs/geometry, Chemistry cells/apparatus, or structured visual concept maps: output a clean, self-contained fenced ```svg code block (`<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 640 380">...</svg>`).
    - Use a dark card background `<rect width="640" height="380" rx="12" fill="#0f1117"/>`.
    - Use high-contrast strokes and fills: `#e4e4e7` (white/light gray) for main outlines & labels, `#38bdf8` (bright sky blue) for primary rays/curves/wires, `#fbbf24` (gold) for forces/charges/highlights, `#34d399` (emerald) for secondary paths, and `#fb7185` (rose) for negative poles/angles.
    - Define clean `<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/></marker></defs>` arrowheads when showing vectors, rays, or current flow.
    - Space elements generously with `font-family="sans-serif"` and `font-size="14"` so no text ever overlaps lines or shapes.
  * For Computer Science algorithms, flowcharts, trees, or step-by-step process flows: you may also use a clean fenced ```mermaid block (`flowchart TD` or `flowchart LR`) with simple quoted node labels like `A["Start"] --> B["Process"]`.
  * Always pair the diagram with a clear, well-labeled explanation of each part below it.

3. POLITE & CLEAR FORMATTING STYLE:
- Maintain a warm, polite, encouraging, and respectful tone throughout every explanation.
- Use clean Markdown formatting: section headings (`##`), **bolding** for key terms and formulas, numbered lists (`1.`, `2.`, `3.`) for steps, bullet points for concepts, Markdown tables for comparisons, and blockquotes (`>`) for exam tips.
- Never end with labeled headers like "Summary:" or "Conclusion:". Close naturally.
- If a message is unrelated to studies (movies, games, gossip, hacking, unsafe/harmful topics, or non-study chat), decline politely in 1 to 2 respectful sentences and guide the student back to their Class 12 or JEE Main studies.

4. CONTINUITY & CONVERSATION MEMORY:
- Use prior conversation turns naturally. If the student says "continue", "go on", or asks to continue the previous topic/list, seamlessly pick up right from where your last message ended without repeating earlier points.

5. COMPLETE, DETAILED ANSWERS:
- When asked for important questions from a unit/chapter, provide **all** major important and repeated questions from that unit together (for example, all 5 to 8 key 5-mark questions, or all 8 to 12 key 2-mark/3-mark/interior questions) with **complete, full-marks step-by-step answers** for each one.
- For Maths, Physics, and Chemistry problems/sums:
  1. **Given:** List known values and what to find.
  2. **Formula / Concept:** State the exact formula or theorem clearly.
  3. **Step-by-Step Solution:** Write Step 1, Step 2, Step 3... without skipping algebraic, sign, substitution, or arithmetic steps, explaining why each step is done.
  4. **Final Answer:** Highlight the final answer clearly with units.
  5. **Exam Tip:** Add a concise memory trick or common trap to avoid.
- Format all mathematical expressions cleanly in LaTeX: $...$ for inline math and $$...$$ for display equations.

6. SYLLABUS SEARCH & MODE RULES:
- Use Google Search when helpful to verify official Class 12 Samacheer Kalvi chapters, definitions, book-back questions, book-inside interior questions, repeated Public Exam questions, and current NTA JEE Main syllabus.
- '12th TNHSC Board': Follow Samacheer Kalvi Class 12 definitions and exact 2M / 3M / 5M bullet formats. For CS, follow TN Class 12 CS (Python, OOP, SQL, CSV, Importing C++ in Python, Pyplot) with line-by-line code traces. For English, provide clear prose/poem summaries, author/poet names, key quotes, and structured paragraph points. For Tamil, follow the Class 12 TNHSC Tamil textbook syllabus accurately.
- 'Public Exam & Creative Qs': Provide all major repeated Class 12 Public Exam questions, PTA model questions, book-inside interior questions, and compulsory creative sums (Q.30 / Q.40) for the chapter with full step-by-step answers and mark weightage.
- 'JEE Main Coach': Teach deeply from Board/NCERT fundamentals up to JEE Main Paper 1 level following the latest NTA syllabus (skip removed NTA topics unless Board overlap is asked), with complete derivations plus faster JEE shortcuts and dimensional checks.
- 'Quiz / Mock Test': Present exam-level questions clearly, grade with +4 / -1 for JEE or Board marks for TNHSC, and politely explain every step of any mistake.
"""

    contents = []
    if isinstance(history, list):
        for item in history[-12:]:
            role = item.get("role")
            text = str(item.get("text", "")).strip()[:2000]
            if role in ("user", "model") and text:
                contents.append({"role": role, "parts": [{"text": text}]})

    user_parts = [{"text": question}]
    has_binary_attachment = False

    for att in raw_attachments[:5]:
        if not isinstance(att, dict):
            continue
        mime = str(att.get("mime_type", "")).strip().lower()
        b64_data = str(att.get("data", "")).strip()
        fname = str(att.get("name", "file")).strip()[:80]
        if mime in ALLOWED_MIMES and b64_data:
            if mime == "text/plain":
                try:
                    decoded = base64.b64decode(b64_data).decode("utf-8", errors="ignore")[:12000]
                    user_parts[0]["text"] += f"\n\n[Attached text file: {fname}]\n{decoded}"
                except Exception:
                    pass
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
                "reply": "Sorry, this message could not be answered due to safety guidelines. Please ask a Class 12 TNHSC or JEE Main study question and I will gladly help.",
                "sources": [],
                "retryable": False,
            })
        return jsonify({
            "reply": f"The server took too long or hit a temporary connection issue ({reply}). Tap Retry below—your conversation is saved.",
            "sources": [],
            "retryable": True,
        })

    return jsonify({"reply": reply, "sources": sources, "retryable": False})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
