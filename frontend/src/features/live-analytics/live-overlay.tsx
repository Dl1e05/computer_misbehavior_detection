import { useEffect, useRef } from 'react'
import { useSession } from '@/app/session'
import { useCameraZones, type CameraZone } from '@/entities/camera/use-camera-zones'
import { can } from '@/entities/user/permissions'
import type { Layers } from './layers'
import { Scene } from './scene'
import type { LiveAnalytics } from './use-live-analytics'

interface LiveOverlayProps {
  cameraId: string
  analytics: Pick<LiveAnalytics, 'subscribe'>
  layers: Layers
  aspectRatio: number
}

const NO_ZONES: CameraZone[] = []
// Redrawing at the full rate of a 165 Hz screen starves the video decoder of an integrated GPU:
// the picture froze for 5-6 s right after the start
const DRAW_MS = 1000 / 30

export function LiveOverlay({ cameraId, analytics, layers, aspectRatio }: LiveOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const session = useSession()
  const zones = useCameraZones(cameraId, session !== null && can(session.user, 'zones.view'))
  const view = useRef({ layers, aspectRatio, zones: NO_ZONES })
  const { subscribe } = analytics

  useEffect(() => {
    view.current = { layers, aspectRatio, zones: zones.data ?? NO_ZONES }
  }, [layers, aspectRatio, zones.data])

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return

    const scene = new Scene(window.matchMedia('(prefers-reduced-motion: reduce)').matches)
    const unsubscribe = subscribe((frame) => scene.push(frame, performance.now()))
    let handle = 0
    let drawnAt = -Infinity
    const draw = (now: number) => {
      handle = requestAnimationFrame(draw)
      // The margin keeps a 60 Hz screen at every second refresh
      if (now - drawnAt < DRAW_MS - 4) return
      drawnAt = now
      const { clientWidth: width, clientHeight: height } = canvas
      const scale = window.devicePixelRatio || 1
      const [pixelWidth, pixelHeight] = [Math.round(width * scale), Math.round(height * scale)]
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth
        canvas.height = pixelHeight
      }
      ctx.setTransform(scale, 0, 0, scale, 0, 0)
      const { layers, aspectRatio, zones } = view.current
      scene.draw(ctx, width, height, aspectRatio, layers, zones, performance.now())
    }
    handle = requestAnimationFrame(draw)
    return () => {
      cancelAnimationFrame(handle)
      unsubscribe()
    }
  }, [subscribe])

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 size-full"
    />
  )
}
