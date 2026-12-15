import os

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from face_routes import router as face_router

load_dotenv()

app = FastAPI()
app.include_router(face_router)  # adds /recognize and /people

_openai_client = None


def get_openai_client():
    """Create the OpenAI client only when speech-to-text is first used, so the
    server still starts (and face recognition still works) without an API key."""
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    return _openai_client


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """Speech to text (Whisper). Needs OPENAI_API_KEY in .env."""
    audio_bytes = await audio.read()
    print("/transcribe got", len(audio_bytes), "bytes")

    try:
        tx = get_openai_client().audio.transcriptions.create(
            model="whisper-1",
            file=("audio.wav", audio_bytes, "audio/wav"),
        )
        return JSONResponse({"text": tx.text or ""})
    except Exception as e:
        print("Transcribe error:", e)
        # Always return normal JSON so Unity never crashes
        return JSONResponse({"text": f"Unable to transcribe: {e}"}, status_code=200)