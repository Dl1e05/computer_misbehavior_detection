import { useCallback, useEffect, useState, type RefObject } from 'react'
import { subscribeMessages } from '@/app/realtime'
import { getSession } from '@/app/session'
import type { LivePerson } from '@/entities/analytics/model'
import { can } from '@/entities/user/permissions'
import type { LiveAnalytics } from '@/features/live-analytics/use-live-analytics'
import { apiClient } from '@/shared/api/client'
import type { components } from '@/shared/api/schema.gen'

type IncidentCard = components['schemas']['IncidentCard']

// Who the Face DB suggests for a participant of a confirmed fight. The search is the backend's: only
// people with a valid consent are in it. The picture is cut from the video already on this screen
// and lives in this page only.
export interface FightCandidate {
  incidentId: string
  participantId: string
  label: string
  shot: string | null
}

interface Shot {
  size: number
  url: string
}

const SHOW_MS = 30_000
// The node answers about a face a few seconds after the alarm
const COLLECT_MS = 15_000
const SHOT_EVERY_MS = 250
const SHOT_PX = 192
const STALE_MS = 1000

async function fetchIncident(id: string): Promise<IncidentCard | null> {
  const { data } = await apiClient.GET('/api/v1/incidents/{incident_id}', {
    params: { path: { incident_id: id } },
  })
  return data ?? null
}

async function fetchCandidate(incidentId: string, participantId: string) {
  const { data } = await apiClient.GET(
    '/api/v1/incidents/{incident_id}/participants/{participant_id}/identification',
    { params: { path: { incident_id: incidentId, participant_id: participantId } } },
  )
  const candidate = data?.status === 'candidate_presented' ? data.candidate : null
  return candidate && !candidate.withdrawn ? candidate.display_label : null
}

// Head and shoulders of the person: a square at the top of the box
function cutHead(video: HTMLVideoElement, person: LivePerson): Shot | null {
  const { videoWidth, videoHeight } = video
  const [x1, y1, x2, y2] = person.box
  const width = (x2 - x1) * videoWidth
  const height = (y2 - y1) * videoHeight
  const size = Math.min(Math.max(height * 0.45, width * 0.8), height, videoWidth, videoHeight)
  if (size < 24) return null
  const left = ((x1 + x2) / 2) * videoWidth - size / 2
  const top = y1 * videoHeight - size * 0.08
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = SHOT_PX
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  ctx.drawImage(
    video,
    Math.min(Math.max(left, 0), videoWidth - size),
    Math.min(Math.max(top, 0), videoHeight - size),
    size,
    size,
    0,
    0,
    SHOT_PX,
    SHOT_PX,
  )
  return { size, url: canvas.toDataURL('image/jpeg', 0.85) }
}

export function useFightCandidate(
  cameraId: string,
  subscribe: LiveAnalytics['subscribe'],
  videoRef: RefObject<HTMLVideoElement | null>,
) {
  const [candidate, setCandidate] = useState<FightCandidate | null>(null)

  useEffect(() => {
    let stopped = false
    let people: LivePerson[] = []
    let peopleAt = -Infinity
    const shots = new Map<string, Shot>()
    // The incident being photographed; a newer fight replaces it
    let fight: { incident: IncidentCard; until: number } | null = null

    const unsubscribeFrames = subscribe((frame) => {
      people = frame?.people ?? []
      peopleAt = performance.now()
    })

    const follow = (incident: IncidentCard) => {
      if (fight?.incident.id !== incident.id) shots.clear()
      fight = { incident, until: performance.now() + COLLECT_MS }
    }

    const photograph = () => {
      const now = performance.now()
      const video = videoRef.current
      if (!fight || now > fight.until || now - peopleAt > STALE_MS || !video?.videoWidth) return
      for (const participant of fight.incident.participants) {
        const person = people.find(({ id }) => id === participant.track_id)
        const shot = person ? cutHead(video, person) : null
        const best = shots.get(participant.id)
        if (shot && (!best || shot.size > best.size)) shots.set(participant.id, shot)
      }
    }
    const timer = setInterval(photograph, SHOT_EVERY_MS)

    const isFightHere = (incident: IncidentCard) =>
      incident.incident_type === 'fight' && incident.camera.id === cameraId

    const present = async (incidentId: string, participantId: string) => {
      // A fight that goes on adds people to the open incident without a new "created" message
      if (!fight?.incident.participants.some(({ id }) => id === participantId)) {
        const incident = await fetchIncident(incidentId)
        if (stopped || !incident || !isFightHere(incident)) return
        follow(incident)
        photograph()
      }
      const label = await fetchCandidate(incidentId, participantId)
      if (stopped || label === null) return
      setCandidate({
        incidentId,
        participantId,
        label,
        shot: shots.get(participantId)?.url ?? null,
      })
    }

    const unsubscribeMessages = subscribeMessages((message) => {
      const session = getSession()
      if (!session || !can(session.user, 'identification.candidate.view')) return

      if (message.type === 'incident.created') {
        if (message.incidentType !== 'fight' || message.cameraId !== cameraId) return
        void fetchIncident(message.incidentId)
          .then((incident) => {
            if (!stopped && incident) follow(incident)
          })
          .catch(() => undefined)
      } else if (message.type === 'identification.updated') {
        const { incidentId, participantId, status } = message
        if (status === 'candidate_presented') {
          void present(incidentId, participantId).catch(() => undefined)
        } else if (status === 'rejected') {
          setCandidate((shown) => (shown?.participantId === participantId ? null : shown))
        }
      }
    })

    return () => {
      stopped = true
      clearInterval(timer)
      unsubscribeFrames()
      unsubscribeMessages()
    }
  }, [cameraId, subscribe, videoRef])

  useEffect(() => {
    if (!candidate) return
    const timer = setTimeout(() => setCandidate(null), SHOW_MS)
    return () => clearTimeout(timer)
  }, [candidate])

  const close = useCallback(() => setCandidate(null), [])
  return { candidate, close }
}
