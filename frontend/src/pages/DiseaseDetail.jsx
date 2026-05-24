import { useEffect, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import api from '../api/axios'

export default function DiseaseDetail() {
  const { id } = useParams()
  const [disease, setDisease] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.get(`/api/diseases/${id}`)
      .then((r) => setDisease(r.data))
      .finally(() => setLoading(false))
  }, [id])

  if (loading) return <div className="py-24 text-center text-gray-500">Loading...</div>
  if (!disease) return (
    <div className="py-24 text-center">
      <p className="text-gray-600 mb-4">Disease not found.</p>
      <Link to="/diseases" className="text-primary-700 hover:underline">← Back to diseases</Link>
    </div>
  )

  return (
    <div className="max-w-3xl mx-auto py-12 px-6">
      <Link to="/diseases" className="text-primary-700 hover:underline text-sm mb-6 block">← Back to diseases</Link>
      <h1 className="text-3xl font-bold mb-2">{disease.name}</h1>
      <p className="text-gray-600 mb-8">{disease.description}</p>

      <div className="space-y-6">
        {[
          { label: 'Symptoms', icon: '🔍', text: disease.symptoms },
          { label: 'Causes', icon: '⚠️', text: disease.causes },
          { label: 'Treatment', icon: '💊', text: disease.treatment },
        ].map(({ label, icon, text }) => (
          <div key={label} className="bg-white rounded-2xl shadow-md p-6">
            <h2 className="text-lg font-bold mb-3">{icon} {label}</h2>
            <p className="text-gray-700 text-sm leading-relaxed">{text}</p>
          </div>
        ))}
      </div>

      <div className="mt-8 text-center">
        <Link
          to="/upload"
          className="inline-block bg-primary-700 hover:bg-primary-600 text-white font-bold px-8 py-3 rounded-xl transition-colors"
        >
          Check Your Rice Leaf
        </Link>
      </div>
    </div>
  )
}
