import { Link } from 'react-router-dom'
import { useEffect, useState } from 'react'
import api from '../api/axios'
import DiseaseCard from '../components/DiseaseCard'

export default function Home() {
  const [diseases, setDiseases] = useState([])

  useEffect(() => {
    api.get('/api/diseases').then((r) => setDiseases(r.data)).catch(() => {})
  }, [])

  return (
    <div>
      {/* Hero */}
      <section className="bg-gradient-to-br from-primary-800 to-primary-600 text-white py-24 px-6 text-center">
        <h1 className="text-4xl md:text-5xl font-extrabold mb-4">
          🌾 Rice Leaf Disease Detector
        </h1>
        <p className="text-lg md:text-xl text-primary-100 max-w-2xl mx-auto mb-8">
          Upload a photo of a rice leaf and our AI will instantly detect whether it has
          Bacterial Leaf Blight, Brown Spot, or Leaf Smut — with treatment recommendations.
        </p>
        <Link
          to="/upload"
          className="inline-block bg-white text-primary-800 font-bold px-8 py-4 rounded-xl text-lg hover:bg-primary-50 transition-colors shadow-lg"
        >
          Detect Disease Now
        </Link>
      </section>

      {/* How it works */}
      <section className="max-w-5xl mx-auto py-16 px-6">
        <h2 className="text-3xl font-bold text-center mb-12">How It Works</h2>
        <div className="grid md:grid-cols-3 gap-8">
          {[
            { step: '1', icon: '📸', title: 'Upload Image', desc: 'Take a photo of your rice leaf and upload it to our platform.' },
            { step: '2', icon: '🤖', title: 'AI Analysis', desc: 'Our MobileNetV2 model analyzes the leaf for disease patterns.' },
            { step: '3', icon: '💊', title: 'Get Results', desc: 'Receive a diagnosis with confidence scores and treatment advice.' },
          ].map(({ step, icon, title, desc }) => (
            <div key={step} className="text-center p-6 bg-white rounded-2xl shadow-md">
              <div className="text-4xl mb-4">{icon}</div>
              <div className="w-8 h-8 bg-primary-700 text-white rounded-full flex items-center justify-center font-bold text-sm mx-auto mb-3">
                {step}
              </div>
              <h3 className="font-bold text-lg mb-2">{title}</h3>
              <p className="text-gray-600 text-sm">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Disease preview */}
      {diseases.length > 0 && (
        <section className="bg-gray-100 py-16 px-6">
          <div className="max-w-5xl mx-auto">
            <h2 className="text-3xl font-bold text-center mb-12">Detectable Diseases</h2>
            <div className="grid md:grid-cols-3 gap-6">
              {diseases.map((d) => <DiseaseCard key={d.id} disease={d} />)}
            </div>
            <div className="text-center mt-8">
              <Link to="/diseases" className="text-primary-700 font-semibold hover:underline">
                View full disease guide →
              </Link>
            </div>
          </div>
        </section>
      )}
    </div>
  )
}
