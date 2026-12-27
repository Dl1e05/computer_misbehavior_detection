import { useState } from 'react'

export const LAYERS = [
  { id: 'boxes', label: 'Рамки' },
  { id: 'labels', label: 'Подписи' },
  { id: 'skeletons', label: 'Скелеты' },
  { id: 'trails', label: 'Следы' },
  { id: 'zones', label: 'Зоны' },
] as const

export type LayerId = (typeof LAYERS)[number]['id']
export type Layers = Record<LayerId | 'visible', boolean>

const STORAGE_KEY = 'crimetor.live-layers'
const DEFAULT_LAYERS: Layers = {
  visible: true,
  boxes: true,
  labels: true,
  skeletons: true,
  trails: true,
  zones: true,
}

function loadLayers(): Layers {
  const layers = { ...DEFAULT_LAYERS }
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null')
    if (typeof saved === 'object' && saved !== null) {
      for (const key of Object.keys(layers) as (keyof Layers)[]) {
        const value = (saved as Record<string, unknown>)[key]
        if (typeof value === 'boolean') layers[key] = value
      }
    }
  } catch {
    // Broken or unavailable storage: the defaults stay
  }
  return layers
}

export function useLayers() {
  const [layers, setLayers] = useState(loadLayers)

  const toggle = (id: keyof Layers) => {
    const next = { ...layers, [id]: !layers[id] }
    setLayers(next)
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
    } catch {
      // The choice then lives until the page reloads
    }
  }

  return { layers, toggle }
}
