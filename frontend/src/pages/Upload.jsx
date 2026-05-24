import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { useNavigate } from 'react-router-dom'
import api from '../api/axios'

export default function Upload() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const navigate = useNavigate()

  const onDrop = useCallback((accepted) => {
    if (!accepted.length) return
    const f = accepted[0]
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setError('')
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/jpeg': [], 'image/png': [], 'image/webp': [] },
    maxSize: 10 * 1024 * 1024,
    multiple: false,
    onDropRejected: () => setError('File rejected. Must be JPG/PNG/WebP under 10 MB.'),
  })

  const handleSubmit = async () => {
    if (!file) return
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', file)
      const { data } = await api.post('/api/predict', form)
      navigate(`/result/${data.prediction_id}`, { state: { result: data } })
    } catch (e) {
      setError(e.response?.data?.detail || 'Prediction failed. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-2xl mx-auto py-12 px-6">
      <h1 className="text-3xl font-bold mb-2">Detect Disease</h1>
      <p className="text-gray-600 mb-8">Upload a clear photo of a rice leaf to get an instant diagnosis.</p>

      <div
        {...getRootProps()}
        className={`border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer transition-colors ${
          isDragActive ? 'border-primary-500 bg-primary-50' : 'border-gray-300 hover:border-primary-400 bg-white'
        }`}
      >
        <input {...getInputProps()} />
        {preview ? (
          <img src={preview} alt="preview" className="max-h-64 mx-auto rounded-xl object-contain" />
        ) : (
          <>
            <div className="text-5xl mb-4">🌿</div>
            <p className="text-lg font-medium text-gray-700">
              {isDragActive ? 'Drop the image here' : 'Drag & drop a rice leaf image'}
            </p>
            <p className="text-sm text-gray-500 mt-1">or click to browse · JPG, PNG, WebP · max 10 MB</p>
          </>
        )}
      </div>

      {error && <p className="mt-3 text-red-600 text-sm">{error}</p>}

      {file && (
        <div className="mt-4 flex gap-3">
          <button
            onClick={handleSubmit}
            disabled={loading}
            className="flex-1 bg-primary-700 hover:bg-primary-600 disabled:opacity-60 text-white font-bold py-3 rounded-xl transition-colors"
          >
            {loading ? 'Analyzing...' : 'Detect Disease'}
          </button>
          <button
            onClick={() => { setFile(null); setPreview(null) }}
            className="px-4 py-3 border border-gray-300 rounded-xl hover:bg-gray-50 text-gray-700 transition-colors"
          >
            Clear
          </button>
        </div>
      )}
    </div>
  )
}
