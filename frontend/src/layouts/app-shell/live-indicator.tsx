import clsx from 'clsx'
import { useConnectionState } from '@/app/realtime'
import { useNow } from '@/shared/lib/use-now'
import type { ConnectionState } from '@/shared/realtime/realtime-client'
import { VisuallyHidden } from '@/shared/ui/visually-hidden'

const TIME_FORMAT = new Intl.DateTimeFormat('ru-RU', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

const STATE_VIEW = {
  live: {
    label: 'LIVE',
    hint: 'связь с сервером есть, события приходят сразу',
    dot: 'bg-accent shadow-glow motion-safe:animate-live-pulse',
  },
  connecting: {
    label: 'ПОДКЛЮЧЕНИЕ',
    hint: 'устанавливается соединение с сервером',
    dot: 'bg-muted',
  },
  reconnecting: {
    label: 'ПЕРЕПОДКЛЮЧЕНИЕ',
    hint: 'связь с сервером потеряна, данные могут быть устаревшими',
    dot: 'bg-amber',
  },
  offline: {
    label: 'НЕТ СВЯЗИ',
    hint: 'нет подключения к сети, данные могут быть устаревшими',
    dot: 'bg-muted',
  },
} as const satisfies Record<ConnectionState, { label: string; hint: string; dot: string }>

export function LiveIndicator() {
  const connection = useConnectionState()
  const now = useNow()
  const view = STATE_VIEW[connection]

  return (
    <div className="flex items-center gap-2">
      <span role="status" className="flex items-center gap-2">
        <span aria-hidden="true" className={clsx('size-1.5 flex-none rounded-dot', view.dot)} />
        <span className="text-[11px] tracking-[.14em] text-secondary">{view.label}</span>
        <VisuallyHidden>, {view.hint}</VisuallyHidden>
      </span>
      <time dateTime={now.toISOString()} className="text-[13px] text-ink-soft tabular-nums">
        {TIME_FORMAT.format(now)}
      </time>
    </div>
  )
}
