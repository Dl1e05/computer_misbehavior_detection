import { useEffect, useState, type ReactNode } from 'react'
import clsx from 'clsx'
import { EyeIcon, EyeOffIcon, PersonFrameIcon } from '@/shared/ui/icons/icons'
import type { Layers } from './layers'
import type { LiveAnalytics } from './use-live-analytics'

interface LiveControlsProps {
  analytics: LiveAnalytics
  layers: Layers
  onToggleLayer: (id: keyof Layers) => void
}

function usePeopleCount(subscribe: LiveAnalytics['subscribe']): number | null {
  const [count, setCount] = useState<number | null>(null)
  useEffect(() => subscribe((frame) => setCount(frame ? frame.people.length : null)), [subscribe])
  return count
}

interface ControlButtonProps {
  pressed: boolean
  onClick: () => void
  disabled?: boolean
  title?: string
  children: ReactNode
}

function ControlButton({ pressed, onClick, disabled, title, children }: ControlButtonProps) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      disabled={disabled}
      title={title}
      onClick={onClick}
      className={clsx(
        'inline-flex min-h-8 cursor-pointer items-center gap-1.5 border bg-overlay px-2.5 text-[12px] leading-4 transition-colors disabled:cursor-not-allowed disabled:text-muted',
        pressed ? 'border-accent text-ink' : 'border-field text-nav enabled:hover:border-ink',
      )}
    >
      {children}
    </button>
  )
}

export function LiveControls({ analytics, layers, onToggleLayer }: LiveControlsProps) {
  const people = usePeopleCount(analytics.subscribe)
  const { connection, state, names, setNames } = analytics
  const stopped = state?.models.filter((model) => !model.on) ?? []

  if (connection !== 'online' || !state) {
    return (
      <span className="block bg-overlay px-[9px] py-1 text-[12px] leading-4 text-secondary">
        {connection === 'connecting' ? 'Аналитика подключается' : 'Аналитика не отвечает'}
      </span>
    )
  }

  return (
    <div className="flex flex-wrap items-center justify-end gap-1.5">
      {names ? (
        <span className="border border-violet bg-overlay px-[9px] py-1.5 text-[12px] leading-4 text-violet">
          Демо: имена в эфире
        </span>
      ) : null}
      {stopped.length > 0 ? (
        <span className="border border-amber-line bg-overlay px-[9px] py-1.5 text-[12px] leading-4 text-amber">
          Выключено: {stopped.map((model) => model.title).join(', ')}
        </span>
      ) : null}
      {people !== null ? (
        <span className="border border-transparent bg-overlay px-[9px] py-1.5 text-[12px] leading-4 text-ink-soft tabular-nums max-sm:hidden">
          В кадре: {people}
        </span>
      ) : null}
      <ControlButton
        pressed={names}
        onClick={() => setNames(!names)}
        disabled={!state.names.available}
        title={state.names.reason ?? undefined}
      >
        <PersonFrameIcon size={16} />
        <span className="max-sm:sr-only">{names ? 'С именами' : 'Без имён'}</span>
      </ControlButton>
      <ControlButton pressed={layers.visible} onClick={() => onToggleLayer('visible')}>
        {layers.visible ? <EyeIcon size={16} /> : <EyeOffIcon size={16} />}
        <span className="max-sm:sr-only">Разметка</span>
      </ControlButton>
    </div>
  )
}
