"""Optional cloud copy of the races in Firebase Firestore (Issue #17).

results/ on the laptop stays the source of truth; the app works the same without the cloud.
The cloud copy keeps what is small and useful to compare races from anywhere: race.json, summary.json,
events and a down-sampled telemetry (videos stay on the laptop).

Turn it on (details: docs/web-app.md):
  1. pip install firebase-admin
  2. Firebase console -> Project settings -> Service accounts -> Generate new private key
  3. save the file as config/firebase-key.json (it is in .gitignore - NEVER commit it: the repo is public)
     or point the FIREBASE_CREDENTIALS environment variable to it
The key gives full access to the project, so it stays on the laptop; the phone never sees it.

Firestore layout:   races/{race id} = {info, summary, events, telemetry: {column: [values]}, uploaded_at}
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from web.races import load_events, load_telemetry, race_dir

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEY = ROOT / "config" / "firebase-key.json"
MAX_ROWS = 600                   # telemetry rows kept in the cloud (one Firestore document is at most 1 MB)


class CloudSync:
    """Optional copy of the races to Firebase. Everything works without it."""

    def __init__(self, credentials: str = None, collection: str = "races", client=None):
        """client: a Firestore client (the tests pass a fake one)."""
        self.collection = collection
        self.error = None
        self._db = client
        if client is not None:
            return
        key = Path(credentials or os.environ.get("FIREBASE_CREDENTIALS") or DEFAULT_KEY)
        if not key.exists():
            self.error = f"no key file ({key.name}) - cloud copy is off"
            return
        try:
            import firebase_admin
            from firebase_admin import credentials as fb_credentials, firestore
        except ImportError:
            self.error = "firebase-admin is not installed (pip install firebase-admin)"
            return
        try:
            app = firebase_admin.initialize_app(fb_credentials.Certificate(str(key)), name="amazing-race")
            self._db = firestore.client(app)
        except Exception as error:     # bad key file, no network at start...
            self.error = f"Firebase: {error}"

    @property
    def enabled(self) -> bool:
        """Is the cloud copy ready to use?"""
        return self._db is not None

    def document(self, race_id: str, root: Path = None) -> dict:
        """One race as one Firestore document, with fewer telemetry rows."""
        path = race_dir(race_id, root)
        with open(path / "telemetry.csv", encoding="utf-8") as f:
            rows = sum(1 for _ in f) - 1
        every = max(1, -(-rows // MAX_ROWS))
        read = lambda name: json.loads((path / name).read_text(encoding="utf-8")) if (path / name).exists() else {}
        return {"id": race_id, "info": read("race.json"), "summary": read("summary.json"),
                "events": load_events(path), "telemetry_every": every,
                "telemetry": load_telemetry(path, every=every),
                "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    def upload(self, race_id: str, root: Path = None) -> dict:
        """Copy one race to the cloud."""
        if not self.enabled:
            raise RuntimeError(self.error or "cloud copy is off")
        doc = self.document(race_id, root)
        self._db.collection(self.collection).document(race_id).set(doc)
        # remember it locally, so the list shows which races are in the cloud
        receipt = {"collection": self.collection, "uploaded_at": doc["uploaded_at"]}
        (race_dir(race_id, root) / "cloud.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return receipt
