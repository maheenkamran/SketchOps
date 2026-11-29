import io
import os
from pathlib import Path
from typing import Optional

import qrcode

from shared import config


def _dir() -> Path:
    p = Path(config.APPS_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _blob():
    conn = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    if not conn:
        return None
    from azure.storage.blob import BlobServiceClient

    svc = BlobServiceClient.from_connection_string(conn)
    cont = svc.get_container_client(os.getenv("AZURE_BLOB_CONTAINER", "sketchops-apps"))
    try:
        cont.create_container()
    except Exception:
        pass
    return cont


def deploy_app(job_id: str, html: str) -> str:
    (_dir() / f"{job_id}.html").write_text(html, encoding="utf-8")
    cont = _blob()
    if cont:
        cont.upload_blob(f"{job_id}.html", html.encode("utf-8"), overwrite=True)
    return f"{config.PUBLIC_BASE_URL.rstrip('/')}/apps/{job_id}"


def load_app(job_id: str) -> Optional[str]:
    f = _dir() / f"{job_id}.html"
    if f.exists():
        return f.read_text(encoding="utf-8")
    cont = _blob()
    if cont:
        try:
            return cont.download_blob(f"{job_id}.html").readall().decode("utf-8")
        except Exception:
            return None
    return None


def qr_png(url: str) -> bytes:
    buf = io.BytesIO()
    qrcode.make(url).save(buf, "PNG")
    return buf.getvalue()
