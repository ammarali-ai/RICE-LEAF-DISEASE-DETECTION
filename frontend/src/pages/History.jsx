import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import api from '../api/axios'

export default function History() {
  const [predictions, setPredictions] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.get('/api/history')
      .then((r) => setPredictions(r.data))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <div className="py-24 text-center text-gray-500">Loading history...</div>

  return (
    <div className="max-w-4xl mx-auto py-12 px-6">
      <div className="flex items-center justify-between mb-8">
        <h1 className="text-3xl font-bold">Prediction History</h1>
        <Link
          to="/upload"
          className="bg-primary-700 hover:bg-primary-600 text-white font-semibold px-5 py-2 rounded-lg transition-colors text-sm"
        >
          New Detection
        </Link>
      </div>

      {predictions.length === 0 ? (
        <div className="text-center py-16 bg-white rounded-2xl shadow-md">
          <p className="text-4xl mb-4">🌾</p>
          <p className="text-gray-600 mb-4">No predictions yet.</p>
          <Link to="/upload" className="text-primary-700 font-semibold hover:underline">
            Make your first detection
          </Link>
        </div>
      ) : (
        <div className="bg-white rounded-2xl shadow-md overflow-hidden">
          <table className="w-full text-sm">
            <thead className="bg-gray-50 text-gray-600 uppercase text-xs">
              <tr>
                <th className="px-6 py-3 text-left">Image</th>
                <th className="px-6 py-3 text-left">Disease</th>
                <th className="px-6 py-3 text-left">Confidence</th>
                <th className="px-6 py-3 text-left">Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100">
              {predictions.map((p) => (
                <tr key={p.id} className="hover:bg-gray-50 transition-colors">
                  <td className="px-6 py-4">
                    <img
                      src={p.image_url}
                      alt="leaf"
                      className="w-12 h-12 rounded-lg object-cover"
                    />
                  </td>
                  <td className="px-6 py-4 font-semibold text-gray-900">{p.predicted_class}</td>
                  <td className="px-6 py-4 text-primary-700 font-bold">
                    {(p.confidence * 100).toFixed(1)}%
                  </td>
                  <td className="px-6 py-4 text-gray-500">
                    {new Date(p.created_at).toLocaleDateString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
