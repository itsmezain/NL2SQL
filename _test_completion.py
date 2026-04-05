"""Test completion with 600s timeout."""
import requests, json

print("Testing Agent Server /completion directly...")
print("This may take 2-5 minutes on CPU. Please wait...")
try:
    r = requests.post(
        "http://localhost:8100/completion",
        json={"question": "/query Count the number of students", "session_name": "university_demo"},
        timeout=600,
    )
    print(f"\nStatus: {r.status_code}")
    data = r.json()
    print(f"Response:\n{json.dumps(data, indent=2, default=str)[:3000]}")
except Exception as e:
    print(f"ERROR: {e}")
