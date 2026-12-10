import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles/index.css'
import { Providers } from '@/app/providers'
import { startRealtime } from '@/app/realtime'
import { revalidateSession } from '@/app/revalidate-session'

const container = document.getElementById('root')
if (!container) throw new Error('Root element #root not found')
const root = createRoot(container)

async function initializeApp() {
  await revalidateSession()
  startRealtime()
  root.render(
    <StrictMode>
      <Providers />
    </StrictMode>,
  )
}

void initializeApp()
