import requests
import os

PREFECT_API_KEY  = os.environ.get("PREFECT_API_KEY")
ACCOUNT_ID       = os.environ.get("ACCOUNT_ID")
WORKSPACE_ID     = os.environ.get("WORKSPACE_ID ")
FLOW_ID          = os.environ.get("FLOW_ID ")

PREFECT_API_URL = (
    f"https://api.prefect.cloud/api/accounts/{ACCOUNT_ID}"
    f"/workspaces/{WORKSPACE_ID}/flows/{FLOW_ID}"
)

headers = {"Authorization": f"Bearer {PREFECT_API_KEY}"}

response = requests.get(PREFECT_API_URL, headers=headers)

if response.status_code == 200:
    flow_info = response.json()
    print("=" * 60)
    print("  FLOW DETAILS (Prefect Cloud API)")
    print("=" * 60)
    print(f"  Flow Name  : {flow_info.get('name', 'N/A')}")
    print(f"  Flow ID    : {flow_info.get('id', 'N/A')}")
    print(f"  Created At : {flow_info.get('created', 'N/A')}")
    print(f"  Tags       : {flow_info.get('tags', [])}")
    print("=" * 60)
else:
    print(f"Error: {response.status_code}")
    print(response.text)
