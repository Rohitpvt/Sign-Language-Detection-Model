"""Unit 2 & Unit 4: Sequence Attention Scorer & Bilingual Emergency Contextualizer."""

import os
import json
import urllib.request

EMERGENCY_PROFILES = {
    "HELP": {
        "severity": "CRITICAL",
        "en": "Immediate assistance requested by a deaf/speech-impaired individual.",
        "hi": "तत्काल सहायता की आवश्यकता है।",
    },
    "PAIN": {
        "severity": "MEDICAL",
        "en": "Person is reporting physical pain and may require medical attention.",
        "hi": "व्यक्ति को शारीरिक दर्द हो रहा है, चिकित्सा सहायता की आवश्यकता हो सकती है।",
    },
    "DOCTOR": {
        "severity": "MEDICAL",
        "en": "Medical emergency: Doctor or ambulance assistance requested.",
        "hi": "चिकित्सा आपातकाल: डॉक्टर या एम्बुलेंस की आवश्यकता है।",
    },
    "FIRE": {
        "severity": "HAZARD",
        "en": "Fire hazard reported! Evacuate and alert fire emergency services.",
        "hi": "आग लगने की सूचना! तुरंत सुरक्षित बाहर निकलें और अग्निशमन सेवा को सूचित करें।",
    },
    "POLICE": {
        "severity": "SECURITY",
        "en": "Security emergency: Police assistance requested immediately.",
        "hi": "सुरक्षा आपातकाल: तुरंत पुलिस सहायता की आवश्यकता है।",
    },
    "SOS": {
        "severity": "CRITICAL",
        "en": "SOS distress signal triggered! Dispatch emergency response.",
        "hi": "SOS संकट संकेत सक्रिय! आपातकालीन सहायता भेजें।",
    },
}


def compute_sequence_attention(message: str) -> list[tuple[str, float]]:
    """
    Compute self-attention weights over characters in the spelled buffer,
    highlighting characters belonging to detected emergency keywords.
    """
    clean = message.upper()
    if not clean:
        return []
    weights = [0.15] * len(clean)
    for kw in EMERGENCY_PROFILES:
        start = 0
        while True:
            idx = clean.find(kw, start)
            if idx == -1:
                break
            for pos in range(idx, idx + len(kw)):
                weights[pos] = 1.0
            start = idx + 1
    total = sum(weights) or 1.0
    return [(ch, round(w / total, 4)) for ch, w in zip(clean, weights)]


def get_emergency_suggestions(message: str) -> list[str]:
    """Return matching emergency keywords whose prefix matches the trailing token."""
    clean = message.strip().upper()
    if not clean:
        return []
    last_tok = clean.split()[-1]
    if not last_tok:
        return []
    return [kw for kw in EMERGENCY_PROFILES if kw.startswith(last_tok) and kw != last_tok]


def contextualize_emergency_message(message: str, api_key: str | None = None) -> dict:
    """
    Generate a clear bilingual emergency alert. Uses Google AI Studio (Gemini API) if an
    API key is provided (Unit 4), and always provides a fast deterministic fallback.
    """
    clean = message.strip().upper()
    matched = [kw for kw in EMERGENCY_PROFILES if kw in clean]
    if not matched:
        return {
            "is_emergency": False,
            "keyword": None,
            "severity": "NORMAL",
            "english": clean,
            "hindi": "",
            "source": "buffer",
        }

    kw = matched[0]
    profile = EMERGENCY_PROFILES[kw]
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    if key:
        try:
            prompt = (
                "You convert sign-language emergency keywords into a calm 1-sentence English + "
                "1-sentence Hindi responder alert. Return ONLY JSON with keys 'english' and 'hindi'. "
                f"Spelled sign buffer: '{clean}' (detected keyword: {kw})."
            )
            payload = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
            }).encode("utf-8")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key.strip()}"
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_text)
                return {
                    "is_emergency": True,
                    "keyword": kw,
                    "severity": profile["severity"],
                    "english": parsed.get("english", profile["en"]),
                    "hindi": parsed.get("hindi", profile["hi"]),
                    "source": "google_ai_studio",
                }
        except Exception:
            pass

    return {
        "is_emergency": True,
        "keyword": kw,
        "severity": profile["severity"],
        "english": profile["en"],
        "hindi": profile["hi"],
        "source": "offline_template",
    }
