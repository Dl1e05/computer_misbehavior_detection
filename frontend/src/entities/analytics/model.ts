// Messages of the ML node (ml/src/vision/live). Titles and texts come from the node, so a new
// model shows up here without a frontend change.
export type StateLevel = 'warn' | 'alarm'

export interface AnalyticsModel {
  id: string
  title: string
  hint: string
  on: boolean
  available: boolean
  reason: string | null
}

export interface AnalyticsState {
  camera: string
  models: AnalyticsModel[]
  names: { available: boolean; reason: string | null }
  can_manage: boolean
}

// Fractions of the frame: x1, y1, x2, y2
export type Box = [number, number, number, number]

export type PersonName =
  { status: 'known'; label: string; score: number } | { status: 'unknown' | 'unsure' | 'searching' }

export interface LivePerson {
  id: number
  box: Box
  conf: number
  states: { model: string; text: string; level: StateLevel }[]
  pose?: [number, number, number][]
  name?: PersonName
}

export interface LiveFire {
  model: string
  text: string
  box: Box
  // null: a number would mislead (a taken thing), only the text is shown
  conf: number | null
  // How long ago the model last saw it: a confirmed fire stays on screen through short misses
  seen_ms?: number
}

export interface LiveFrame {
  t: 'frame'
  session: number
  lag_ms: number
  people: LivePerson[]
  fires: LiveFire[]
}

export type LiveMessage = LiveFrame | ({ t: 'state' } & AnalyticsState) | { t: 'ping' }
