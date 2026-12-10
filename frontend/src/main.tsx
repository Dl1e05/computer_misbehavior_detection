import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles/index.css'
import { Providers } from '@/app/providers'
import { revalidateSession } from '@/app/revalidate-session'

const container = document.getElementById('root')
if (!container) throw new Error('Root element #root not found')

void revalidateSession()

createRoot(container).render(
  <StrictMode>
    <Providers />
  </StrictMode>,
)
