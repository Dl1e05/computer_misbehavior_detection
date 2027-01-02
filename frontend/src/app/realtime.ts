import { useSyncExternalStore } from 'react'
import { initAlertSound, playAlertSound } from '@/shared/audio/alert-sound'
import {
  isIncidentMessage,
  type IncidentMessage,
  type RealtimeMessage,
} from '@/shared/realtime/protocol'
import { createRealtimeClient, type ConnectionState } from '@/shared/realtime/realtime-client'
import { clearAlerts, pushAlert } from './alerts'
import { queryClient } from './query-client'
import { createRealtimeCache } from './realtime-cache'
import { revalidateSessionIfNeeded } from './revalidate-session'
import { clearSession, getSession, subscribeSession } from './session'

const DEFAULT_URL = '/api/v1/realtime'

// The path is resolved against the page, so the socket follows its host and uses wss on https
function realtimeUrl(): string {
  const url = new URL(import.meta.env.VITE_REALTIME_URL || DEFAULT_URL, window.location.href)
  if (url.protocol === 'https:') url.protocol = 'wss:'
  else if (url.protocol === 'http:') url.protocol = 'ws:'
  return url.toString()
}

// The backend flags incident.created and escalation.raised, the other checks guard against a wrong flag
function rings(message: IncidentMessage): boolean {
  return message.sound && message.status !== 'SUSPECTED' && !message.type.startsWith('suspicion.')
}

const cache = createRealtimeCache(queryClient)
const messageListeners = new Set<(message: RealtimeMessage) => void>()

export function subscribeMessages(listener: (message: RealtimeMessage) => void): () => void {
  messageListeners.add(listener)
  return () => {
    messageListeners.delete(listener)
  }
}

function handleMessage(message: RealtimeMessage) {
  cache.apply(message)
  messageListeners.forEach((notify) => notify(message))
  if (!isIncidentMessage(message)) return

  if (message.type === 'incident.created' || message.type === 'escalation.raised') {
    pushAlert({
      id: message.messageId,
      kind: message.type === 'incident.created' ? 'created' : 'escalated',
      incidentId: message.incidentId,
      incidentType: message.incidentType,
      severity: message.severity,
      cameraId: message.cameraId,
    })
  }
  if (rings(message)) playAlertSound(message.incidentId)
}

const client = createRealtimeClient({
  url: realtimeUrl(),
  onMessage: handleMessage,
  onSync: () => {
    cache.refetchAll()
    revalidateSessionIfNeeded()
  },
  onUnauthorized: (token) => {
    if (getSession()?.token === token) clearSession()
  },
})

export function useConnectionState(): ConnectionState {
  return useSyncExternalStore(client.subscribe, client.getState, client.getState)
}

// One socket per tab for as long as a session exists; a new login gets a new socket
export function startRealtime(): void {
  initAlertSound()

  let connectedToken: string | null = null
  const follow = () => {
    const token = getSession()?.token ?? null
    if (token === connectedToken) return
    connectedToken = token
    clearAlerts()
    if (token === null) client.stop()
    else client.start(token)
  }

  subscribeSession(follow)
  follow()
}
