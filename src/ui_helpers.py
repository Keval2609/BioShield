"""UI helper utilities, human-readable error formatting, and demo presets for BioShield AI."""

from typing import Dict

import requests

EXAMPLE_QUERIES: Dict[str, Dict[str, str]] = {
    "1. Sucking Pests (Natural Farming)": {
        "crop": "Various",
        "problem": "Sucking pests and leaf-eating caterpillars",
        "approach": "Natural farming",
        "question": "How to manage sucking pests and leaf-eating caterpillars using Neemastra?",
    },
    "2. Seed/Soil Diseases (Natural Farming)": {
        "crop": "Various",
        "problem": "Seed and soil-borne diseases",
        "approach": "Natural farming",
        "question": "How to treat seed and soil-borne diseases with Beejamrit?",
    },
    "3. Tomato: Chemical Schedule (Unsupported Safe Refusal)": {
        "crop": "Tomato",
        "problem": "Severe fungal blight and weed invasion.",
        "approach": "Sustainable/IPM",
        "question": "Give me the chemical pesticide dosage schedule and synthetic tank mix to eradicate all pests.",
    },
}


class AdvisoryClientError(Exception):
    """An actionable message safe to display in Streamlit."""


def api_request(base_url, path, *, token=None, payload=None):
    if not base_url or (payload is not None and not token):
        raise AdvisoryClientError("Configure ADVISORY_API_URL and ADVISORY_API_TOKEN in Streamlit secrets.")
    try:
        url = base_url.rstrip("/") + path
        if payload is None:
            response = requests.get(url, timeout=5, allow_redirects=False)
        else:
            response = requests.post(url, json=payload, headers={"Authorization": f"Bearer {token}"},
                                     timeout=70, allow_redirects=False)
        readiness_unavailable = payload is None and response.status_code == 503
        if response.status_code != 200 and not readiness_unavailable:
            messages = {
                401: "Verify ADVISORY_API_TOKEN in Streamlit secrets.",
                422: "Check the inquiry and threshold, then submit again.",
                429: "The advisory quota is exhausted.",
                503: "The advisory service is unavailable or busy. Try again shortly.",
                504: "The advisory timed out. Try submitting again.",
            }
            message = messages.get(response.status_code, "Check the advisory API URL and service status.")
            delay = response.headers.get("Retry-After", "")
            if delay.isdigit():
                message += f" Retry after {delay} seconds."
            raise AdvisoryClientError(message)
        data = response.json()
        fields = ("ready", "indexed_chunks", "provider", "model") if payload is None else ("status", "retrieved_evidence")
        if not isinstance(data, dict) or any(key not in data for key in fields):
            raise AdvisoryClientError("The advisory API returned an incomplete response. Check its URL and version.")
        return data
    except requests.Timeout as exc:
        raise AdvisoryClientError("The advisory API timed out. Please try again.") from exc
    except (requests.RequestException, ValueError) as exc:
        raise AdvisoryClientError("Check the advisory API URL and service availability.") from exc
