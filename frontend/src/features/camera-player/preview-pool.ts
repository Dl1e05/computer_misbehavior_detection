import { useEffect, useState } from 'react'

const MAX_PREVIEW_SESSIONS = 10

interface PreviewRequest {
  onGrant: (release: () => void) => void
  release?: () => void
}

const queue: PreviewRequest[] = []
let activeSessions = 0

function grantWaitingRequests() {
  while (activeSessions < MAX_PREVIEW_SESSIONS && queue.length > 0) {
    const request = queue.shift()
    if (!request) return

    activeSessions += 1
    let released = false
    const release = () => {
      if (released) return
      released = true
      activeSessions -= 1
      grantWaitingRequests()
    }
    request.release = release
    request.onGrant(release)
  }
}

function reservePreviewSession(onGrant: PreviewRequest['onGrant']) {
  const request: PreviewRequest = { onGrant }
  queue.push(request)
  grantWaitingRequests()

  return () => {
    if (request.release) {
      request.release()
      return
    }
    const index = queue.indexOf(request)
    if (index !== -1) queue.splice(index, 1)
  }
}

export function useCameraPreviewSlot(requested: boolean) {
  const [granted, setGranted] = useState(false)

  useEffect(() => {
    if (!requested) return

    let mounted = true
    let release: (() => void) | undefined
    const cancel = reservePreviewSession((releaseSession) => {
      if (!mounted) {
        releaseSession()
        return
      }
      release = releaseSession
      setGranted(true)
    })

    return () => {
      mounted = false
      cancel()
      release?.()
      setGranted(false)
    }
  }, [requested])

  return requested && granted
}
