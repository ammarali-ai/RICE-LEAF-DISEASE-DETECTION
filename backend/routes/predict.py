import time

import cloudinary
import cloudinary.uploader
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession

from auth import get_current_user
from config import settings
from database import get_db
from models import Prediction, User
from schemas import PredictResponse

router = APIRouter(prefix="/api", tags=["predict"])

cloudinary.config(
    cloud_name=settings.CLOUDINARY_CLOUD_NAME,
    api_key=settings.CLOUDINARY_API_KEY,
    api_secret=settings.CLOUDINARY_API_SECRET,
)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=422, detail="Only JPEG, PNG, and WebP images are accepted.")

    image_bytes = await file.read()

    predictor = request.app.state.predictor
    try:
        result = predictor.predict(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    upload_result = cloudinary.uploader.upload(
        image_bytes,
        folder="rice-leaf-disease",
        resource_type="image",
    )
    image_url = upload_result["secure_url"]

    prediction = Prediction(
        user_id=current_user.id,
        image_url=image_url,
        predicted_class=result["disease"],
        confidence=result["confidence"],
        all_confidences=result["all_confidences"],
    )
    db.add(prediction)
    await db.commit()
    await db.refresh(prediction)

    return PredictResponse(
        disease=result["disease"],
        confidence=result["confidence"],
        all_confidences=result["all_confidences"],
        image_url=image_url,
        prediction_id=prediction.id,
    )
