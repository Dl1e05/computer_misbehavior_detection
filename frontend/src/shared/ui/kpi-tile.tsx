import type { ReactNode } from 'react'
import clsx from 'clsx'
import { Panel } from './panel'

interface KpiTileProps {
  label: string
  value: ReactNode
  sub?: ReactNode
  tone?: 'default' | 'amber'
}

export function KpiTile({ label, value, sub, tone = 'default' }: KpiTileProps) {
  return (
    <Panel className="flex min-w-0 flex-col gap-2 px-[18px] py-4">
      <span className="text-[11px] tracking-[.14em] text-secondary uppercase">{label}</span>
      <span
        className={clsx(
          'text-[30px] leading-[1.1] font-semibold tabular-nums',
          tone === 'amber' ? 'text-amber' : 'text-ink',
        )}
      >
        {value}
      </span>
      {sub ? <span className="text-[13px] leading-[1.45] text-secondary">{sub}</span> : null}
    </Panel>
  )
}
