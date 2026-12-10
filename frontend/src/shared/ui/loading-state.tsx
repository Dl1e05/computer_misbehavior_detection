import { Panel } from './panel'

export function LoadingState({ label = 'Загрузка' }: { label?: string }) {
  return (
    <Panel role="status" className="flex items-center gap-3 px-6 py-8">
      <span
        aria-hidden="true"
        className="size-1.5 flex-none rounded-dot bg-accent motion-safe:animate-live-pulse"
      />
      <span className="text-[14px] leading-[1.55] text-secondary">{label}</span>
    </Panel>
  )
}
