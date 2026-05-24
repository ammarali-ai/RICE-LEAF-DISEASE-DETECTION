import { Link, useNavigate } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'

export default function Navbar() {
  const { isAuthenticated, user, logout } = useAuth()
  const navigate = useNavigate()

  const handleLogout = () => {
    logout()
    navigate('/')
  }

  return (
    <nav className="bg-primary-800 text-white shadow-lg">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          <Link to="/" className="flex items-center gap-2 font-bold text-xl">
            <span className="text-2xl">🌾</span>
            <span>RiceGuard AI</span>
          </Link>

          <div className="flex items-center gap-6 text-sm font-medium">
            <Link to="/" className="hover:text-primary-200 transition-colors">Home</Link>
            <Link to="/diseases" className="hover:text-primary-200 transition-colors">Diseases</Link>
            {isAuthenticated ? (
              <>
                <Link to="/upload" className="hover:text-primary-200 transition-colors">Detect</Link>
                <Link to="/history" className="hover:text-primary-200 transition-colors">History</Link>
                <button
                  onClick={handleLogout}
                  className="bg-primary-600 hover:bg-primary-500 px-4 py-2 rounded-lg transition-colors"
                >
                  Logout
                </button>
              </>
            ) : (
              <>
                <Link to="/login" className="hover:text-primary-200 transition-colors">Login</Link>
                <Link
                  to="/register"
                  className="bg-primary-600 hover:bg-primary-500 px-4 py-2 rounded-lg transition-colors"
                >
                  Sign Up
                </Link>
              </>
            )}
          </div>
        </div>
      </div>
    </nav>
  )
}
