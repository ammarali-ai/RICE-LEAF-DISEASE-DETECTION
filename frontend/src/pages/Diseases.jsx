import { useEffect, useState } from 'react'
import api from '../api/axios'
import DiseaseCard from '../components/DiseaseCard'

export default function Diseases() {
  const [diseases, setDiseases] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.get('/api/diseases')
      .then((r) => setDiseases(r.data))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <div className="py-24 text-center text-gray-500">Loading diseases...</div>

  return (
    <div className="max-w-5xl mx-auto py-12 px-6">
      <h1 className="text-3xl font-bold mb-2">Rice Leaf Diseases</h1>
      <p className="text-gray-600 mb-8">
        Learn about the three diseases our AI model can detect in rice leaves.
      </p>
      <div className="grid md:grid-cols-3 gap-6">
        {diseases.map((d) => <DiseaseCard key={d.id} disease={d} />)}
      </div>
    </div>
  )
}
