"""Run this once after migrations to seed the diseases table."""
import asyncio

from sqlalchemy import select
from database import AsyncSessionLocal
from models import Disease

DISEASES = [
    {
        "name": "Bacterial Leaf Blight",
        "description": (
            "Bacterial leaf blight is one of the most destructive diseases of rice, "
            "caused by the bacterium Xanthomonas oryzae pv. oryzae. It can reduce yields "
            "by 20-30% and up to 75% in severe cases."
        ),
        "symptoms": (
            "Water-soaked to yellowish stripes on leaf margins that later turn yellow to white. "
            "Leaves wilt and roll up. Creamy bacterial ooze visible on cut ends of infected stems. "
            "In severe cases, entire leaves turn white and die."
        ),
        "causes": (
            "Caused by Xanthomonas oryzae pv. oryzae. Spreads through infected water, "
            "wind-driven rain, and contaminated tools. Favored by warm temperatures (25-34°C), "
            "high humidity, and flood conditions."
        ),
        "treatment": (
            "Use resistant varieties. Avoid excess nitrogen fertilizer. "
            "Apply copper-based bactericides (copper hydroxide or copper oxychloride). "
            "Drain fields during flood periods. Remove and destroy infected plant debris. "
            "Practice crop rotation."
        ),
    },
    {
        "name": "Brown Spot",
        "description": (
            "Brown spot, caused by the fungus Cochliobolus miyabeanus (formerly Helminthosporium oryzae), "
            "is a widespread foliar disease that can cause significant yield losses, especially in "
            "nutrient-deficient soils."
        ),
        "symptoms": (
            "Oval to circular dark brown lesions with yellow halos on leaves. "
            "Lesions are typically 1-2 cm long with a light brown center. "
            "Severe infection causes premature leaf death. "
            "Brown discoloration may also appear on glumes and grains."
        ),
        "causes": (
            "Caused by Cochliobolus miyabeanus. Favored by silicon and potassium deficiencies, "
            "temperatures of 16-36°C, and relative humidity above 80%. "
            "Spreads through infected seeds, airborne conidia, and crop debris."
        ),
        "treatment": (
            "Improve soil nutrition, especially potassium and silicon. "
            "Use certified disease-free seeds. Apply fungicides (propiconazole, iprodione) "
            "at early infection stages. Maintain proper water management. "
            "Use resistant or tolerant varieties."
        ),
    },
    {
        "name": "Leaf Smut",
        "description": (
            "Leaf smut is caused by the fungus Entyloma oryzae and is generally considered "
            "a minor disease. It rarely causes significant economic losses but can reduce "
            "photosynthesis in heavily infected plants."
        ),
        "symptoms": (
            "Small, slightly raised, angular to oval black spots on leaf blades and sheaths. "
            "Spots are typically 1-5 mm, with black powdery spore masses visible on the surface. "
            "Infected areas turn pale green to yellow. "
            "In severe cases, leaves may become chlorotic."
        ),
        "causes": (
            "Caused by Entyloma oryzae. Spreads via airborne spores and infected plant debris. "
            "Favored by high humidity and warm temperatures. "
            "More common in lowland irrigated rice systems."
        ),
        "treatment": (
            "Generally does not require chemical treatment. Improve field drainage. "
            "Reduce plant density to improve air circulation. "
            "Remove and burn infected crop residues after harvest. "
            "Apply fungicides only in severe outbreak cases."
        ),
    },
]


async def seed():
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Disease))
        existing = result.scalars().all()
        if existing:
            print(f"Diseases table already has {len(existing)} records. Skipping seed.")
            return

        for data in DISEASES:
            db.add(Disease(**data))
        await db.commit()
        print(f"Seeded {len(DISEASES)} disease records.")


if __name__ == "__main__":
    asyncio.run(seed())
