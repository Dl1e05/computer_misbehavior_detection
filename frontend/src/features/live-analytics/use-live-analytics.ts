import { useCallback, useEffect, useRef, useState } from 'react'
import { LiveApiError, readLiveStream, switchModel } from '@/entities/analytics/live-api'
import type { AnalyticsState, LiveFrame } from '@/entities/analytics/model'

export type LiveConnection = 'connecting' | 'online' | 'offline'
type FrameListener = (frame: LiveFrame | null) => void

// The node sends a ping every 2 s: a longer silence means a dead connection
const SILENCE_MS = 8000
const RETRY_MS = [1000, 2000, 4000, 8000]

export interface LiveAnalytics {
  connection: LiveConnection
  problem: string | null
  state: AnalyticsState | null
  names: boolean
  setNames: (on: boolean) => void
  pendingModel: string | null
  switchError: string | null
  setModel: (model: string, on: boolean) => void
  subscribe: (listener: FrameListener) => () => void
}

// Frames go to the canvas past React: 8 messages a second must not re-render the page
export function useLiveAnalytics(code: string, enabled: boolean): LiveAnalytics {
  const listeners = useRef(new Set<FrameListener>())
  const [connection, setConnection] = useState<LiveConnection>('connecting')
  const [problem, setProblem] = useState<string | null>(null)
  const [state, setState] = useState<AnalyticsState | null>(null)
  // Names are never remembered: every visit starts without them
  const [names, setNames] = useState(false)
  const [pendingModel, setPendingModel] = useState<string | null>(null)
  const [switchError, setSwitchError] = useState<string | null>(null)

  useEffect(() => {
    if (!enabled) return
    let attempt = 0
    let stopped = false
    let abort = new AbortController()
    let retryTimer: ReturnType<typeof setTimeout> | undefined
    let silenceTimer: ReturnType<typeof setTimeout> | undefined
    const emit = (frame: LiveFrame | null) => listeners.current.forEach((notify) => notify(frame))

    const connect = async () => {
      abort = new AbortController()
      const { signal } = abort
      const watchSilence = () => {
        clearTimeout(silenceTimer)
        silenceTimer = setTimeout(() => abort.abort(), SILENCE_MS)
      }
      let reason: string | null = null
      try {
        watchSilence()
        await readLiveStream(code, names, signal, (message) => {
          if (stopped) return
          watchSilence()
          attempt = 0
          if (message.t === 'frame') emit(message)
          if (message.t === 'state') {
            setState(message)
            setConnection('online')
            setProblem(null)
          }
        })
      } catch (error) {
        if (error instanceof LiveApiError) {
          reason = error.message
          if (names && error.status === 403) setNames(false)
        }
      }
      clearTimeout(silenceTimer)
      if (stopped) return
      emit(null)
      setConnection('offline')
      setProblem(reason ?? 'Узел аналитики не отвечает')
      retryTimer = setTimeout(
        () => void connect(),
        RETRY_MS[Math.min(attempt, RETRY_MS.length - 1)],
      )
      attempt += 1
    }

    void connect()
    return () => {
      stopped = true
      clearTimeout(retryTimer)
      clearTimeout(silenceTimer)
      abort.abort()
      emit(null)
    }
  }, [code, enabled, names])

  const subscribe = useCallback((listener: FrameListener) => {
    listeners.current.add(listener)
    return () => {
      listeners.current.delete(listener)
    }
  }, [])

  const setModel = (model: string, on: boolean) => {
    if (pendingModel !== null) return
    setPendingModel(model)
    setSwitchError(null)
    switchModel(code, model, on)
      .then(setState)
      .catch((error: unknown) =>
        setSwitchError(error instanceof LiveApiError ? error.message : 'Не удалось переключить'),
      )
      .finally(() => setPendingModel(null))
  }

  return {
    connection: enabled ? connection : 'offline',
    problem,
    state,
    names,
    setNames,
    pendingModel,
    switchError,
    setModel,
    subscribe,
  }
}
