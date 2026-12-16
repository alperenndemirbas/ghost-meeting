"""Create the Label Studio project and import the pre-labeled frames.

Run once, after scripts/start_labelstudio.sh is up and scripts/prelabel.py
has written data/testset/prelabels.json.

Usage:
    python scripts/setup_labelstudio.py
"""

import json
from pathlib import Path

import requests
from dotenv import dotenv_values

URL = "http://localhost:8080"
TITLE = "Room person test set"
IMAGES = Path("data/testset/images").resolve()
PRELABELS = Path("data/testset/prelabels.json")
CONFIG = Path("scripts/labelstudio_config.xml")


def main() -> None:
    token = dotenv_values("secrets/labelstudio.env")["LS_TOKEN"]
    session = requests.Session()
    session.headers["Authorization"] = f"Token {token}"

    existing = session.get(f"{URL}/api/projects", params={"title": TITLE}).json()["results"]
    if any(p["title"] == TITLE for p in existing):
        raise SystemExit(f"Project '{TITLE}' already exists; delete it in the UI to start over.")

    project = session.post(
        f"{URL}/api/projects",
        json={"title": TITLE, "label_config": CONFIG.read_text(), "show_collab_predictions": True},
    ).json()

    # Label Studio only serves local files that belong to a storage the
    # project knows about. We register the folder but do not sync it:
    # the tasks come from the import below, with their predictions.
    session.post(
        f"{URL}/api/storages/localfiles",
        json={"project": project["id"], "title": "frames", "path": str(IMAGES), "use_blob_urls": True},
    ).raise_for_status()

    tasks = json.loads(PRELABELS.read_text())
    response = session.post(f"{URL}/api/projects/{project['id']}/import", json=tasks)
    response.raise_for_status()
    print(f"Project {project['id']}: imported {response.json()['task_count']} tasks")
    print(f"Open {URL}/projects/{project['id']}")


if __name__ == "__main__":
    main()
