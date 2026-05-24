import { useLocation, useNavigate, useParams } from 'react-router-dom'
import { useEffect, useState } from 'react'
import api from '../api/axios'
import ConfidenceChart from '../components/ConfidenceChart'

export default function Result() {
  const { id } = useParams()
  const { state } = useLocation()
  const navigate = useNavigate()
  const [result, setResult] = useState(state?.result || null)
  const [disease, setDisease] = useState(null)
  const [loading, setLoading] = useState(!state?.result)

  useEffect(() => {
    if (!result) {
      // If navigated directly via URL, we don't have the result — show error
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!result) return
    api.get('/api/diseases')
      .then((r) => {
        const match = r.data.find((d) => d.name.toLowerCase() === result.disease.toLowerCase())
        setDisease(match || null)
      })
      .catch(() => {})
  }, [result])

  if (loading) return <div className="py-24 text-center text-gray-500">Loading...</div>
  if (!result) return (
    <div className="py-24 text-center">
      <p className="text-gray-600 mb-4">Result not found.</p>
      <button onClick={() => navigate('/upload')} className="text-primary-700 font-semibold hover:underline">
        Run a new detection
      </button>
    </div>
  )

  const confidencePct = (result.confidence * 100).toFixed(1)

  return (
    <div className="max-w-3xl mx-auto py-12 px-6">
      <h1 className="text-3xl font-bold mb-8">Detection Result</h1>

      {/* Main result */}
      <div className="bg-white rounded-2xl shadow-md p-6 mb-6">
        <div className="flex items-start justify-between mb-4">
          <div>
            <p className="text-sm text-gray-500 uppercase tracking-wide font-semibold mb-1">Detected Disease</p>
            <h2 className="text-2xl font-extrabold text-primary-800">{result.disease}</h2>
          </div>
          <div className="text-right">
            <p className="text-sm text-gray-500 mb-1">Confidence</p>
            <p className="text-3xl font-extrabold text-primary-700">{confidencePct}%</p>
          </div>
        </div>

        {result.image_url && (
          <img src={result.image_url} alt="uploaded leaf" className="w-full max-h-64 object-contain rounded-xl mb-4 bg-gray-50" />
        )}
      </div>

      {/* Confidence chart */}
      <div className="bg-white rounded-2xl shadow-md p-6 mb-6">
        <h3 className="font-bold text-lg mb-4">Confidence Breakdown</h3>
        <ConfidenceChart allConfidences={result.all_confidences} />
      </div>

      {/* Disease info */}
      {disease && (
        <div className="bg-white rounded-2xl shadow-md p-6 mb-6">
          <h3 className="font-bold text-lg mb-4">Disease Information</h3>
          <div className="space-y-3 text-sm text-gray-700">
            <div><span className="font-semibold">Description:</span> {disease.description}</div>
            <div><span className="font-semibold">Symptoms:</span> {disease.symptoms}</div>
            <div><span className="font-semibold">Causes:</span> {disease.causes}</div>
            <div><span className="font-semibold">Treatment:</span> {disease.treatment}</div>
          </div>
        </div>
      )}

      <div className="flex gap-4">
        <button
          onClick={() => navigate('/upload')}
          className="flex-1 bg-primary-700 hover:bg-primary-600 text-white font-bold py-3 rounded-xl transition-colors"
        >
          Try Another Image
        </button>
        <button
          onClick={() => navigate('/history')}
          className="flex-1 border border-gray-300 hover:bg-gray-50 text-gray-700 font-bold py-3 rounded-xl transition-colors"
        >
          View History
        </button>
      </div>
    </div>
  )
}
