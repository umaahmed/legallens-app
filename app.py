import os
import json
import re
import logging
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)
CORS(app)

api_key = os.environ.get("GROQ_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1") if api_key else None

def detect_prompt_injection(text):
    patterns = [r"ignore previous instructions", r"disregard all prior", r"system prompt override"]
    return any(re.search(p, text.lower()) for p in patterns)

# --- PYTHON MATH ENGINE ---
def calculate_risk_score(issues):
    score = 0
    for issue in issues:
        severity = issue.get("severity", 0)
        issue_type = issue.get("type", "ambiguity")

        if issue_type == "explicit_risk":
            score += severity * 3
        elif issue_type == "implicit_risk":
            score += severity * 2
        elif issue_type == "ambiguity":
            score += severity * 1.5

    score = min(score, 100)

    has_tracking = any(i.get("type") == "implicit_risk" for i in issues)
    has_ambiguity = any(i.get("type") == "ambiguity" for i in issues)

    if has_tracking and score < 35:
        score = 35
    if has_ambiguity and score < 30:
        score = 30

    return int(score)

def calculate_confidence(issues):
    if not issues: return 95
    ambiguity_count = sum(1 for i in issues if i.get("type") == "ambiguity")
    ratio = ambiguity_count / len(issues)
    confidence = 90 - (ratio * 30)
    return int(max(55, confidence))

# --- LLM ENGINE ---
def run_extraction(text):
    system_prompt = (
        "You are a legal risk analysis engine. Your job is to IDENTIFY and CLASSIFY risks in the given legal text. "
        "DO NOT calculate total risk score. DO NOT apply formulas. "
        "YOUR TASK: For each detected issue, return: issue (short label), evidence (exact sentence), explanation, severity (1-10), type ('explicit_risk', 'implicit_risk', 'ambiguity'). "
        "DETECTION RULES: 'analyze interactions' -> implicit_risk (tracking). 'usage patterns' -> implicit_risk (profiling). vague words ('may', 'certain', 'some') -> ambiguity. "
        "SEVERITY GUIDELINES: 1-3 minor; 4-6 moderate (ambiguity, tracking); 7-8 strong risk; 9-10 critical legal danger. "
        "IMPORTANT: Ambiguity alone = 4-5. Profiling/tracking = 5-7. Explicit harmful clauses = 8+. "
        "USER IMPACT (MANDATORY): For every issue, the 'explanation' MUST end with the exact phrase 'What this means for you: ' followed by a simple, short explanation of 1) What the company can do, and 2) How it affects the user. Keep it short but clear. "
        "EXPECTED JSON FORMAT:\n"
        "{\n"
        "  \"issues\": [{\"issue\": \"string\", \"evidence\": \"string\", \"explanation\": \"string\", \"severity\": 0, \"type\": \"string\"}],\n"
        "  \"data_collected\": [\"string\"]\n"
        "}"
    )

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": text}],
            temperature=0.0
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"Extraction Error: {e}")
        return None

def run_audit(original_text, extracted_json):
    system_prompt = (
        "You are an Auditor. Verify that every 'evidence' field is an exact, verbatim substring of the ORIGINAL TEXT. "
        "Ensure every explanation ends with 'What this means for you:' and clearly states what the company can do and how it affects the user. "
        "If evidence is hallucinated, remove the issue. Output the corrected JSON in the exact same format."
    )
    payload = f"ORIGINAL TEXT:\n{original_text}\n\nJSON:\n{json.dumps(extracted_json)}"
    
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": payload}],
            temperature=0.0
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return extracted_json

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    text = data.get("text", "").strip()
    mode = data.get("mode", "deep") 

    if not text: return jsonify({"error": "No text provided"}), 400
    if detect_prompt_injection(text): return jsonify({"error": "Prompt injection detected."}), 403
    if not client: return jsonify({"error": "API Client not initialized."}), 500
    if len(text.split()) * 1.3 > 25000: return jsonify({"error": "Payload exceeds limits."}), 413

    raw_result = run_extraction(text)
    if not raw_result: return jsonify({"error": "Extraction failed."}), 500

    if mode == "deep":
        raw_result = run_audit(text, raw_result)

    issues = raw_result.get("issues", [])
    
    risk_score = calculate_risk_score(issues)
    confidence = calculate_confidence(issues)

    red_flags = []
    standard_risks = []
    
    for issue in issues:
        issue["category"] = issue.get("type", "ambiguity").replace("_", " ").title()
        if issue.get("type") == "explicit_risk" or issue.get("severity", 0) >= 8:
            red_flags.append(issue)
        else:
            standard_risks.append(issue)

    final_payload = {
        "risk_score": risk_score,
        "confidence": confidence,
        "summary": f"Detected {len(issues)} total issues, including {len(red_flags)} critical red flags.",
        "red_flags": red_flags,
        "risks": standard_risks,
        "data_collected": raw_result.get("data_collected", [])
    }

    return jsonify(final_payload)

if __name__ == "__main__":
    from waitress import serve
    port = int(os.environ.get("PORT", 5000))
    print(f"Server starting on port {port}...")
    try:
        serve(app, host="0.0.0.0", port=port)
    except Exception as e:
        print(f"FATAL ERROR: {e}")