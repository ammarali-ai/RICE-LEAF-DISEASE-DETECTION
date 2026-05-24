from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models import Disease
from schemas import DiseaseOut

router = APIRouter(prefix="/api", tags=["diseases"])


@router.get("/diseases", response_model=list[DiseaseOut])
async def list_diseases(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Disease).order_by(Disease.id))
    return result.scalars().all()


@router.get("/diseases/{disease_id}", response_model=DiseaseOut)
async def get_disease(disease_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Disease).where(Disease.id == disease_id))
    disease = result.scalar_one_or_none()
    if not disease:
        raise HTTPException(status_code=404, detail="Disease not found")
    return disease
