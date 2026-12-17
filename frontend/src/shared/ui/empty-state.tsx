import type { ReactNode } from 'react'
import { Panel } from './panel'

interface EmptyStateProps {
  title: string
  description?: ReactNode
  action?: ReactNode
}

export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <Panel className="flex flex-col items-start gap-2.5 px-6 py-8">
      <span className="text-[16px] leading-[1.3] font-semibold">{title}</span>
      {description ? (
        <span className="text-[14px] leading-[1.55] text-secondary">{description}</span>
      ) : null}
      {action}
    </Panel>
  )
}
