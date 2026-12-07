"""FastAPI routes for face recognition. Plug into main.py with two lines:

    from face_routes import router as face_router
    app.include_router(face_router)
"""
import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from face_service import FaceService

router = APIRouter()
_service = None


def get_service():
    global _service
    if _service is None:
        _service = FaceService()
    return _service


@router.post("/recognize")
async def recognize(image: UploadFile = File(...)):
    """Take one camera frame, return every face in it with the matched person.

    Response: {"width", "height", "faces": [{"box": [x, y, w, h], "known", "name",
    "info", "score", "detect_score"}]}. Box coordinates are in image pixels with
    the origin at the top-left. Errors come back as JSON (status 200) with an
    "error" field, matching the style of the existing endpoints.
    """
    data = await image.read()
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode the uploaded image.")
        faces = get_service().identify(img)
        height, width = img.shape[:2]
        print(f"/recognize {width}x{height}: " +
              (", ".join(f"{f['name']} ({f['score']})" for f in faces) or "no faces"))
        return JSONResponse({"width": width, "height": height, "faces": faces})
    except Exception as e:
        print("ERROR in /recognize:", repr(e))
        return JSONResponse({"width": 0, "height": 0, "faces": [], "error": str(e)})


@router.get("/people")
def people():
    """List enrolled people (names, info, photo counts). Never returns embeddings."""
    try:
        return {"people": get_service().list_people()}
    except Exception as e:
        return {"people": [], "error": str(e)}
