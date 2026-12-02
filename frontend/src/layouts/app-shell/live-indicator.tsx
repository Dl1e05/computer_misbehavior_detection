import clsx from 'clsx'
import { useBackendStatus, type BackendStatus } from '@/shared/api/health'
import { useNow } from '@/shared/lib/use-now'
import { VisuallyHidden } from '@/shared/ui/visually-hidden'

const TIME_FORMAT = new Intl.DateTimeFormat('ru-RU', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

const STATUS_VIEW = {
  online: {
    label: 'LIVE',
    hint: 'связь с сервером есть',
    dot: 'bg-accent shadow-glow motion-safe:animate-live-pulse',
  },
  offline: {
    label: 'НЕТ СВЯЗИ',
    hint: 'сервер недоступен, данные могут быть устаревшими',
    dot: 'bg-muted',
  },
  checking: {
    label: 'ПОДКЛЮЧЕНИЕ',
    hint: 'проверка связи с сервером',
    dot: 'bg-muted',
  },
} as const satisfies Record<BackendStatus, { label: string; hint: string; dot: string }>

export function LiveIndicator() {
  const status = useBackendStatus()
  const now = useNow()
  const view = STATUS_VIEW[status]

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
