"""HTTP wrapper. POST /extract with the raw PDF as body and `Authorization: Bearer <EXTRACTOR_TOKEN>`."""
import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request

from extract import extract

TOKEN = os.environ.get("EXTRACTOR_TOKEN", "")
MAX_BYTES = 25 * 1024 * 1024
app = FastAPI(title="pdf-extractor")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/extract")
async def extract_endpoint(request: Request, authorization: str = Header(default="")):
    if not TOKEN:
        raise HTTPException(500, "EXTRACTOR_TOKEN is not configured")
    if not hmac.compare_digest(authorization, f"Bearer {TOKEN}"):
        raise HTTPException(401, "bad token")
    body = await request.body()
    if not body.startswith(b"%PDF"):
        raise HTTPException(400, "not a PDF")
    if len(body) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    try:
        return extract(body)
    except Exception as e:  # corrupt / encrypted PDFs
        raise HTTPException(422, f"could not read PDF: {type(e).__name__}: {e}")
