import { useNavigate } from 'react-router-dom'
import { ArrowLeft } from 'lucide-react'

/** Authentication pages always return directly to the public home page. */
export default function BackButton() {
  const navigate = useNavigate()
  const back = () => navigate('/', { replace: true })
  return (
    <button type="button" onClick={back} className="absolute top-4 left-4 z-20 inline-flex items-center gap-2 rounded-full bg-white/90 border border-green-100 shadow-sm px-4 py-2 text-sm font-semibold text-[#064E3B] hover:bg-white">
      <ArrowLeft size={18} />Back
    </button>
  )
}
