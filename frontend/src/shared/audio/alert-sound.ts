import { useSyncExternalStore } from 'react'

export interface AlertSoundState {
  muted: boolean
  // An alert arrived while the browser still blocks audio, the user has to interact with the page
  blocked: boolean
}

const MUTE_STORAGE_KEY = 'crimetor.alert-sound-muted'
const UNLOCK_EVENTS = ['pointerdown', 'pointerup', 'keydown'] as const
const SAME_ALERT_WINDOW_MS = 10_000
const BEEP_HZ = [880, 660, 880, 660]
const BEEP_S = 0.2
const GAP_S = 0.06
const PEAK_GAIN = 0.3

const listeners = new Set<() => void>()
const recentAlerts = new Map<string, number>()
let context: AudioContext | null = null
let busyUntil = 0
let state: AlertSoundState = { muted: readMuted(), blocked: false }

function readMuted(): boolean {
  try {
    return localStorage.getItem(MUTE_STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

function update(patch: Partial<AlertSoundState>) {
  const next = { ...state, ...patch }
  if (next.muted === state.muted && next.blocked === state.blocked) return
  state = next
  listeners.forEach((listener) => listener())
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function getState(): AlertSoundState {
  return state
}

export function useAlertSoundState(): AlertSoundState {
  return useSyncExternalStore(subscribe, getState, getState)
}

export function setAlertSoundMuted(muted: boolean): void {
  try {
    if (muted) localStorage.setItem(MUTE_STORAGE_KEY, '1')
    else localStorage.removeItem(MUTE_STORAGE_KEY)
  } catch {
    // Storage is unavailable: the choice lasts until the page reloads
  }
  update({ muted, blocked: muted ? false : state.blocked })
}

// Browsers keep an AudioContext suspended until a user gesture, so it is created and resumed inside one
export function unlockAlertSound(): void {
  if (typeof AudioContext === 'undefined') return
  try {
    context ??= new AudioContext()
    const unlocking = context
    void unlocking.resume().then(
      () => {
        if (unlocking.state !== 'running') return
        update({ blocked: false })
        UNLOCK_EVENTS.forEach((name) => window.removeEventListener(name, unlockAlertSound, true))
      },
      () => undefined,
    )
  } catch {
    // Audio is not available in this browser: alerts stay visual
  }
}

export function initAlertSound(): void {
  UNLOCK_EVENTS.forEach((name) => window.addEventListener(name, unlockAlertSound, true))
  window.addEventListener('storage', (event) => {
    if (event.key === MUTE_STORAGE_KEY || event.key === null) update({ muted: readMuted() })
  })
}

function playTone(audio: AudioContext) {
  const start = audio.currentTime + 0.02
  BEEP_HZ.forEach((hz, index) => {
    const at = start + index * (BEEP_S + GAP_S)
    const oscillator = audio.createOscillator()
    const gain = audio.createGain()
    oscillator.type = 'triangle'
    oscillator.frequency.value = hz
    gain.gain.setValueAtTime(0.0001, at)
    gain.gain.exponentialRampToValueAtTime(PEAK_GAIN, at + 0.01)
    gain.gain.exponentialRampToValueAtTime(0.0001, at + BEEP_S)
    oscillator.connect(gain).connect(audio.destination)
    oscillator.start(at)
    oscillator.stop(at + BEEP_S + 0.02)
  })
  busyUntil = start + BEEP_HZ.length * (BEEP_S + GAP_S)
}

// The key is the incident: a repeated alert for it within the window does not ring again
export function playAlertSound(key: string): void {
  const now = Date.now()
  recentAlerts.forEach((playedAt, recentKey) => {
    if (now - playedAt > SAME_ALERT_WINDOW_MS) recentAlerts.delete(recentKey)
  })
  if (recentAlerts.has(key) || state.muted) return
  recentAlerts.set(key, now)

  if (!context || context.state !== 'running') {
    update({ blocked: true })
    return
  }
  // One tone is already sounding, a second alarm would only blur it
  if (context.currentTime < busyUntil) return
  try {
    playTone(context)
  } catch {
    // A failed tone must not break message handling
  }
}
