import { useNow } from '@/shared/lib/use-now'

const CLOCK_FORMAT = new Intl.DateTimeFormat('ru-RU', {
  day: '2-digit',
  month: '2-digit',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

export function LiveClock({ className }: { className?: string }) {
  const now = useNow()

  return (
    <time dateTime={now.toISOString()} className={className}>
      {CLOCK_FORMAT.format(now).replace(',', '')}
    </time>
  )
}
