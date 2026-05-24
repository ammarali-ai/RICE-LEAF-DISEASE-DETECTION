from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, EmailStr


# ── Auth ──────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    id: UUID
    name: str
    email: str
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Prediction ─────────────────────────────────────────────────────────────────

class PredictionOut(BaseModel):
    id: UUID
    image_url: str
    predicted_class: str
    confidence: float
    all_confidences: dict[str, float]
    created_at: datetime

    model_config = {"from_attributes": True}


class PredictResponse(BaseModel):
    disease: str
    confidence: float
    all_confidences: dict[str, float]
    image_url: str
    prediction_id: UUID


# ── Disease ────────────────────────────────────────────────────────────────────

class DiseaseOut(BaseModel):
    id: int
    name: str
    description: str
    symptoms: str
    causes: str
    treatment: str
    image_url: Optional[str] = None

    model_config = {"from_attributes": True}
