import os
import requests

API_URL = "https://api.cerebras.ai/v1/chat/completions"
HEADERS = {
    "Authorization": "Bearer csk-frvwjpwcpvttdxpkwevhpjjctkf88fe9yhm4mecv6jtmy82d",
    "Content-Type": "application/json"
}
payload = {
    "model": "zai-glm-4.7",
    "messages": [
        {"role": "user", "content": "Test. Reply with LEVEL: 5"}
    ],
    "temperature": 0.0,
    "max_tokens": 100
}

try:
    response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=10)
    print("Status Code:", response.status_code)
    print("Response JSON:", response.json())
except Exception as e:
    print("Exception:", e)
