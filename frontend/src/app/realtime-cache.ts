import type { Query, QueryClient } from '@tanstack/react-query'
import { identityKeys } from '@/entities/incident/identity-keys'
import { isIncidentMessage, type RealtimeMessage } from '@/shared/realtime/protocol'

const COALESCE_MS = 300
const ALL_ROOTS = ['incidents', 'cameras', 'analytics', 'health'] as const
const ANALYTICS_ROOTS = ['analytics', 'health'] as const

export interface RealtimeCache {
  apply: (message: RealtimeMessage) => void
  refetchAll: () => void
}

// Lists and counters of any incident, but the card of an incident only when that one changed
function isIncidentQuery(query: Query, incidentIds: ReadonlySet<string>): boolean {
  const [root, scope, id] = query.queryKey
  if (root !== 'incidents') return false
  return scope !== 'detail' || (typeof id === 'string' && incidentIds.has(id))
}

export function createRealtimeCache(queryClient: QueryClient): RealtimeCache {
  let incidentIds = new Set<string>()
  // incidentId and participantId of each identification that changed
  let identities = new Map<string, readonly [string, string]>()
  let cameras = false
  let analytics = false
  let timer: ReturnType<typeof setTimeout> | undefined

  function flush() {
    timer = undefined
    const changedIncidents = incidentIds
    incidentIds = new Set()
    const changedIdentities = identities
    identities = new Map()

    if (changedIncidents.size > 0) {
      void queryClient.invalidateQueries({
        predicate: (query) => isIncidentQuery(query, changedIncidents),
      })
    }
    changedIdentities.forEach(([incidentId, participantId]) => {
      void queryClient.invalidateQueries({
        queryKey: identityKeys.participant(incidentId, participantId),
      })
    })
    if (cameras) void queryClient.invalidateQueries({ queryKey: ['cameras'] })
    if (analytics) {
      ANALYTICS_ROOTS.forEach((root) => void queryClient.invalidateQueries({ queryKey: [root] }))
    }
    cameras = false
    analytics = false
  }

  function schedule() {
    timer ??= setTimeout(flush, COALESCE_MS)
  }

  return {
    apply(message) {
      if (message.type === 'identification.updated') {
        incidentIds.add(message.incidentId)
        const { incidentId, participantId } = message
        identities.set(`${incidentId}/${participantId}`, [incidentId, participantId])
      } else if (isIncidentMessage(message)) incidentIds.add(message.incidentId)
      else if (message.type === 'camera.status_changed') cameras = true
      else analytics = true
      schedule()
    },
    refetchAll() {
      clearTimeout(timer)
      timer = undefined
      incidentIds = new Set()
      identities = new Map()
      cameras = false
      analytics = false
      ALL_ROOTS.forEach((root) => void queryClient.invalidateQueries({ queryKey: [root] }))
    },
  }
}
