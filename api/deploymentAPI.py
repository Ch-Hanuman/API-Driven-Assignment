import requests
import os

PREFECT_API_KEY  = os.environ.get("PREFECT_API_KEY")
ACCOUNT_ID       = os.environ.get("ACCOUNT_ID")
WORKSPACE_ID     = os.environ.get("WORKSPACE_ID ")
DEPLOYMENT_ID    = os.environ.get("DEPLOYMENT_ID ")

PREFECT_API_URL = (
    f"https://api.prefect.cloud/api/accounts/{ACCOUNT_ID}"
    f"/workspaces/{WORKSPACE_ID}/deployments/{DEPLOYMENT_ID}"
)

headers = {"Authorization": f"Bearer {PREFECT_API_KEY}"}

response = requests.get(PREFECT_API_URL, headers=headers)

if response.status_code == 200:
    d = response.json()
    print("=" * 60)
    print("  DEPLOYMENT DETAILS (Prefect Cloud API)")
    print("=" * 60)
    print(f"  Deployment Name : {d.get('name', 'N/A')}")
    print(f"  Deployment ID   : {d.get('id', 'N/A')}")
    print(f"  Flow ID         : {d.get('flow_id', 'N/A')}")
    print(f"  Status          : {d.get('status', 'N/A')}")
    schedule = d.get('schedule', {})
    interval = schedule.get('interval', 'N/A') if schedule else 'N/A'
    if isinstance(interval, (int, float)):
        interval = f"{int(interval)} seconds ({int(interval)//60} minutes)"
    print(f"  Schedule        : Every {interval}")
    print(f"  Tags            : {d.get('tags', [])}")
    print(f"  Created At      : {d.get('created', 'N/A')}")
    print("=" * 60)
else:
    print(f"Error: {response.status_code}")
    print(response.text)
