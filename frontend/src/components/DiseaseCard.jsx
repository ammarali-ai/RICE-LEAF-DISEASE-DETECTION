import { Link } from 'react-router-dom'

const SEVERITY_COLORS = {
  High: 'bg-red-100 text-red-700',
  Medium: 'bg-yellow-100 text-yellow-700',
  Low: 'bg-green-100 text-green-700',
}

const SEVERITY_MAP = {
  'Bacterial Leaf Blight': 'High',
  'Brown Spot': 'Medium',
  'Leaf Smut': 'Low',
}

export default function DiseaseCard({ disease }) {
  const severity = SEVERITY_MAP[disease.name] || 'Medium'

  return (
    <div className="bg-white rounded-2xl shadow-md hover:shadow-xl transition-shadow p-6 flex flex-col gap-3">
      <div className="flex items-start justify-between">
        <h3 className="text-lg font-bold text-gray-900">{disease.name}</h3>
        <span className={`text-xs font-semibold px-2 py-1 rounded-full ${SEVERITY_COLORS[severity]}`}>
          {severity}
        </span>
      </div>
      <p className="text-sm text-gray-600 line-clamp-3">{disease.description}</p>
      <Link
        to={`/diseases/${disease.id}`}
        className="mt-auto text-sm font-medium text-primary-700 hover:text-primary-900 transition-colors"
      >
        Learn more →
      </Link>
    </div>
  )
}
