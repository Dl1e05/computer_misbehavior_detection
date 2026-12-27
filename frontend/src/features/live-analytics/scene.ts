import type { Box, LiveFire, LiveFrame, LivePerson, StateLevel } from '@/entities/analytics/model'
import type { CameraZone } from '@/entities/camera/use-camera-zones'
import type { Layers } from './layers'

// Drawing of the live overlay. The node sends about 8 frames a second; between them every box
// moves smoothly from where it is to the newest place.

const MOVE_MS = 130
const GONE_MS = 350
const LOCK_MS = 320
const TRAIL_MS = 4000
const TRAIL_STEP_MS = 90
const PACE_MS = 1000
const STALE_MS = 2500
// The node looks for fire about 3 times a second: a longer silence is a miss
const FIRE_MISS_MS = 800
const POSE_MIN_CONF = 0.35
// With more people in the frame the plates keep only the name and the state
const CROWD = 6

const COLOR = {
  bg: '#090b10',
  ink: '#f0eee9',
  soft: '#d9ded3',
  calm: '#4fc1b0',
  name: '#b48cf0',
  warn: '#f2a33a',
  alarm: '#ef5148',
  zone: '#6fa8ff',
  plate: 'rgba(9, 11, 16, 0.84)',
} as const

// prettier-ignore
const BONES = [
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6],
] as const

interface Track {
  person: LivePerson
  from: Box
  box: Box
  fromPose?: LivePerson['pose']
  pose?: LivePerson['pose']
  movedAt: number
  bornAt: number
  seenAt: number
  trail: { x: number; y: number; h: number; at: number }[]
}

interface View {
  x: number
  y: number
  w: number
  h: number
  unit: number
}

const mix = (a: number, b: number, k: number) => a + (b - a) * k
const mixBox = (a: Box, b: Box, k: number): Box => [
  mix(a[0], b[0], k),
  mix(a[1], b[1], k),
  mix(a[2], b[2], k),
  mix(a[3], b[3], k),
]

function levelOf(person: LivePerson): StateLevel | null {
  if (person.states.some((state) => state.level === 'alarm')) return 'alarm'
  return person.states.length > 0 ? 'warn' : null
}

function colorOf(person: LivePerson): string {
  const level = levelOf(person)
  if (level) return COLOR[level]
  return person.name?.status === 'known' ? COLOR.name : COLOR.calm
}

function rgba(hex: string, alpha: number): string {
  const n = Number.parseInt(hex.slice(1), 16)
  return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`
}

function duration(ms: number): string {
  const seconds = Math.floor(ms / 1000)
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`
}

export class Scene {
  private tracks = new Map<number, Track>()
  private fires: LiveFire[] = []
  private session: number | null = null
  private frameAt = -Infinity
  private readonly calmMotion: boolean

  constructor(calmMotion: boolean) {
    this.calmMotion = calmMotion
  }

  push(frame: LiveFrame | null, now: number) {
    if (!frame || (this.session !== null && frame.session !== this.session)) this.tracks.clear()
    this.session = frame?.session ?? null
    this.fires = frame?.fires ?? []
    if (!frame) return
    this.frameAt = now

    for (const person of frame.people) {
      const old = this.tracks.get(person.id)
      const track: Track = old ?? {
        person,
        from: person.box,
        box: person.box,
        movedAt: now,
        bornAt: now,
        seenAt: now,
        trail: [],
      }
      if (old) {
        const k = this.progress(old, now)
        track.from = mixBox(old.from, old.box, k)
        track.fromPose = this.poseAt(old, k)
      }
      track.person = person
      track.box = person.box
      track.pose = person.pose
      track.movedAt = track.seenAt = now
      const last = track.trail.at(-1)
      if (!last || now - last.at >= TRAIL_STEP_MS) {
        const [x1, y1, x2, y2] = person.box
        track.trail.push({ x: (x1 + x2) / 2, y: y2, h: y2 - y1, at: now })
      }
      this.tracks.set(person.id, track)
    }
  }

  draw(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    aspect: number,
    layers: Layers,
    zones: CameraZone[],
    now: number,
  ) {
    ctx.clearRect(0, 0, width, height)
    if (!layers.visible) return
    const view = fit(width, height, aspect)
    ctx.lineJoin = 'miter'

    if (layers.zones) zones.forEach((zone) => drawZone(ctx, view, zone))
    if (now - this.frameAt > STALE_MS) this.tracks.clear()

    for (const [id, track] of this.tracks) {
      if (now - track.seenAt > GONE_MS) this.tracks.delete(id)
    }
    // Far people first, so the label of a near one stays on top
    const tracks = [...this.tracks.values()].sort((a, b) => a.box[3] - b.box[3])
    const placed: Rect[] = []

    if (layers.trails) tracks.forEach((track) => drawTrail(ctx, view, track, now))
    for (const track of tracks) {
      const k = this.progress(track, now)
      const alpha = 1 - Math.min(1, Math.max(0, now - track.seenAt - 200) / (GONE_MS - 200))
      ctx.globalAlpha = alpha
      if (layers.skeletons) drawPose(ctx, view, this.poseAt(track, k), colorOf(track.person))
      if (layers.boxes) this.drawBox(ctx, view, track, mixBox(track.from, track.box, k), now)
    }
    ctx.globalAlpha = 1
    if (now - this.frameAt <= STALE_MS) {
      for (const fire of this.fires) {
        const r = place(view, fire.box)
        const missed = (fire.seen_ms ?? 0) > FIRE_MISS_MS
        if (layers.boxes) corners(ctx, r, COLOR.alarm, view.unit, missed ? 0 : this.pulse(now))
        if (layers.labels) {
          const lines = [
            { text: fire.text, color: COLOR.alarm, strong: true },
            ...(fire.conf === null
              ? []
              : [
                  {
                    text: missed ? 'Уточняется' : `Уверенность ${Math.round(fire.conf * 100)}%`,
                    color: COLOR.alarm,
                  },
                ]),
          ]
          plate(ctx, view, r, lines, placed)
        }
      }
    }
    if (layers.labels) {
      const crowd = tracks.length > CROWD
      for (const track of tracks.toReversed()) {
        const box = mixBox(track.from, track.box, this.progress(track, now))
        plate(ctx, view, place(view, box), labelLines(track, now, crowd), placed)
      }
    }
  }

  private progress(track: Track, now: number): number {
    return this.calmMotion ? 1 : Math.min(1, (now - track.movedAt) / MOVE_MS)
  }

  private poseAt(track: Track, k: number): LivePerson['pose'] {
    const { fromPose, pose } = track
    if (!pose || !fromPose || k >= 1) return pose
    return pose.map(([x, y, conf], i) => {
      const [fx, fy, fconf] = fromPose[i] ?? [x, y, 0]
      // A joint that was hidden has no place to move from
      return fconf < POSE_MIN_CONF ? [x, y, conf] : [mix(fx, x, k), mix(fy, y, k), conf]
    })
  }

  private pulse(now: number): number {
    return this.calmMotion ? 0.14 : 0.1 + 0.08 * Math.sin(now / 220)
  }

  private drawBox(ctx: CanvasRenderingContext2D, view: View, track: Track, box: Box, now: number) {
    const r = place(view, box)
    const born = this.calmMotion ? 1 : Math.min(1, (now - track.bornAt) / LOCK_MS)
    const grow = (1 - born) ** 3 * 22 * view.unit
    const rect = { x: r.x - grow, y: r.y - grow, w: r.w + 2 * grow, h: r.h + 2 * grow }
    const alarm = levelOf(track.person) === 'alarm'
    corners(ctx, rect, colorOf(track.person), view.unit, alarm ? this.pulse(now) : 0)
  }
}

interface Rect {
  x: number
  y: number
  w: number
  h: number
}

interface Line {
  text: string
  color: string
  strong?: boolean
}

// The video is shown with object-contain: the same box on the canvas
function fit(width: number, height: number, aspect: number): View {
  const w = Math.min(width, height * aspect)
  const h = w / aspect
  return {
    x: (width - w) / 2,
    y: (height - h) / 2,
    w,
    h,
    unit: Math.min(1.6, Math.max(0.8, w / 860)),
  }
}

function place(view: View, [x1, y1, x2, y2]: Box): Rect {
  return {
    x: view.x + x1 * view.w,
    y: view.y + y1 * view.h,
    w: (x2 - x1) * view.w,
    h: (y2 - y1) * view.h,
  }
}

function corners(
  ctx: CanvasRenderingContext2D,
  r: Rect,
  color: string,
  unit: number,
  fill: number,
) {
  if (fill > 0) {
    ctx.fillStyle = rgba(color, fill)
    ctx.fillRect(r.x, r.y, r.w, r.h)
  }
  ctx.strokeStyle = rgba(color, fill > 0 ? 0.7 : 0.32)
  ctx.lineWidth = 1
  ctx.strokeRect(r.x, r.y, r.w, r.h)

  const arm = Math.min(18 * unit, r.w * 0.3, r.h * 0.3)
  ctx.strokeStyle = color
  ctx.lineWidth = 2 * unit
  ctx.beginPath()
  for (const [cx, cy, dx, dy] of [
    [r.x, r.y, 1, 1],
    [r.x + r.w, r.y, -1, 1],
    [r.x, r.y + r.h, 1, -1],
    [r.x + r.w, r.y + r.h, -1, -1],
  ] as const) {
    ctx.moveTo(cx + dx * arm, cy)
    ctx.lineTo(cx, cy)
    ctx.lineTo(cx, cy + dy * arm)
  }
  ctx.stroke()
}

function drawTrail(ctx: CanvasRenderingContext2D, view: View, track: Track, now: number) {
  while (track.trail[0] && now - track.trail[0].at > TRAIL_MS) track.trail.shift()
  const color = colorOf(track.person)
  ctx.lineCap = 'round'
  for (let i = 1; i < track.trail.length; i += 1) {
    const a = track.trail[i - 1]
    const b = track.trail[i]
    if (!a || !b) continue
    const life = 1 - (now - b.at) / TRAIL_MS
    ctx.strokeStyle = rgba(color, 0.75 * life)
    ctx.lineWidth = (0.6 + 2 * life) * view.unit
    ctx.beginPath()
    ctx.moveTo(view.x + a.x * view.w, view.y + a.y * view.h)
    ctx.lineTo(view.x + b.x * view.w, view.y + b.y * view.h)
    ctx.stroke()
  }
  ctx.lineCap = 'butt'
}

function drawPose(
  ctx: CanvasRenderingContext2D,
  view: View,
  pose: LivePerson['pose'],
  color: string,
) {
  if (!pose) return
  const point = (i: number) => {
    const p = pose[i]
    return p && p[2] >= POSE_MIN_CONF
      ? { x: view.x + p[0] * view.w, y: view.y + p[1] * view.h }
      : null
  }
  ctx.strokeStyle = rgba(color, 0.6)
  ctx.lineWidth = 1.5 * view.unit
  ctx.beginPath()
  for (const [i, j] of BONES) {
    const a = point(i)
    const b = point(j)
    if (!a || !b) continue
    ctx.moveTo(a.x, a.y)
    ctx.lineTo(b.x, b.y)
  }
  ctx.stroke()
  ctx.fillStyle = COLOR.ink
  const size = 2.6 * view.unit
  for (let i = 5; i < pose.length; i += 1) {
    const p = point(i)
    if (p) ctx.fillRect(p.x - size / 2, p.y - size / 2, size, size)
  }
}

function drawZone(ctx: CanvasRenderingContext2D, view: View, zone: CameraZone) {
  if (!zone.active || zone.polygon.length < 3) return
  ctx.beginPath()
  let top = { x: 0, y: Infinity }
  for (const [px = 0, py = 0] of zone.polygon) {
    const p = { x: view.x + px * view.w, y: view.y + py * view.h }
    ctx.lineTo(p.x, p.y)
    if (p.y < top.y) top = p
  }
  ctx.closePath()
  ctx.fillStyle = rgba(COLOR.zone, 0.08)
  ctx.fill()
  ctx.setLineDash([6 * view.unit, 5 * view.unit])
  ctx.strokeStyle = rgba(COLOR.zone, 0.75)
  ctx.lineWidth = 1.2 * view.unit
  ctx.stroke()
  ctx.setLineDash([])
  ctx.font = `500 ${11 * view.unit}px "Inter Variable", sans-serif`
  ctx.textBaseline = 'top'
  ctx.fillStyle = COLOR.zone
  ctx.fillText(zone.name, top.x + 6 * view.unit, top.y + 6 * view.unit)
}

// Body heights per second over the last second: does not depend on how far the person is
function pace(track: Track, now: number): string | null {
  const recent = track.trail.filter((p) => now - p.at <= PACE_MS)
  const first = recent[0]
  const last = recent.at(-1)
  if (!first || !last || last.at - first.at < PACE_MS * 0.6) return null
  const way = Math.hypot((last.x - first.x) * 1.6, last.y - first.y)
  const speed = way / Math.max(last.h, 0.05) / ((last.at - first.at) / 1000)
  return speed < 0.18 ? 'На месте' : 'Движется'
}

function labelLines(track: Track, now: number, crowd: boolean): Line[] {
  const { person } = track
  const color = colorOf(person)
  const { name } = person
  const lines: Line[] = [
    name?.status === 'known'
      ? { text: name.label, color: COLOR.name, strong: true }
      : { text: `Человек ${person.id}`, color, strong: true },
  ]
  if (name?.status === 'known') {
    lines.push({ text: `Сходство ${Math.round(name.score * 100)}%`, color: COLOR.name })
  } else if (name) {
    const text = { unknown: 'Нет в базе', unsure: 'Не уверен', searching: 'Ищу лицо' }[name.status]
    lines.push({ text, color: COLOR.name })
  }
  for (const state of person.states) lines.push({ text: state.text, color: COLOR[state.level] })
  if (crowd) return lines
  const moving = person.states.length === 0 ? pace(track, now) : null
  if (moving) lines.push({ text: moving, color: COLOR.calm })
  lines.push({ text: `В кадре ${duration(now - track.bornAt)}`, color: COLOR.soft })
  return lines
}

const overlaps = (a: Rect, b: Rect) =>
  a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h

function plate(ctx: CanvasRenderingContext2D, view: View, box: Rect, all: Line[], placed: Rect[]) {
  // Small far people get one line, or the plates would cover the picture
  const lines =
    box.h < 70 * view.unit ? all.slice(0, all.some((l) => l.color === COLOR.alarm) ? 2 : 1) : all
  const u = view.unit
  const [size, row, padX, padY, mark] = [11.5 * u, 16 * u, 7 * u, 5 * u, 5 * u]
  const font = (strong?: boolean) =>
    `${strong ? 600 : 400} ${size}px "Inter Variable", ui-sans-serif, sans-serif`
  let textWidth = 0
  for (const line of lines) {
    ctx.font = font(line.strong)
    textWidth = Math.max(textWidth, ctx.measureText(line.text).width)
  }
  const w = textWidth + padX * 2 + mark + 6 * u
  const h = lines.length * row + padY * 2
  const gap = 6 * u
  const inside = (r: Rect): Rect => ({
    ...r,
    x: Math.min(Math.max(r.x, view.x), view.x + view.w - w),
    y: Math.min(Math.max(r.y, view.y), view.y + view.h - h),
  })
  const right = box.x + box.w + gap
  const options: Rect[] = [
    { x: right, y: box.y, w, h },
    { x: box.x - gap - w, y: box.y, w, h },
    { x: box.x, y: box.y - gap - h, w, h },
    { x: right, y: box.y + box.h - h, w, h },
  ].map(inside)
  // Nowhere free: people stand in a crowd, leave this plate out rather than pile them up
  const spot = options.find(
    (r) => !placed.some((p) => overlaps(p, r)) && (!overlaps(r, box) || r.y + r.h <= box.y),
  )
  const urgent = lines.some((l) => l.color === COLOR.alarm)
  const rect = spot ?? (urgent ? options[0] : undefined)
  if (!rect) return
  placed.push(rect)

  ctx.fillStyle = COLOR.plate
  ctx.fillRect(rect.x, rect.y, w, h)
  ctx.fillStyle = lines[0]?.color ?? COLOR.calm
  ctx.fillRect(rect.x, rect.y, 2 * u, h)
  ctx.textBaseline = 'middle'
  lines.forEach((line, i) => {
    const y = rect.y + padY + row * (i + 0.5)
    ctx.fillStyle = line.color
    ctx.fillRect(rect.x + padX, y - mark / 2, mark, mark)
    ctx.font = font(line.strong)
    ctx.fillStyle = line.strong ? COLOR.ink : COLOR.soft
    ctx.fillText(line.text, rect.x + padX + mark + 6 * u, y)
  })
}
