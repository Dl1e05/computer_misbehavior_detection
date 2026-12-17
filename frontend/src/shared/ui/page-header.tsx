import type { ReactNode } from 'react'

interface PageHeaderProps {
  eyebrow: string
  title: string
  subtitle?: ReactNode
  actions?: ReactNode
}

export function PageHeader({ eyebrow, title, subtitle, actions }: PageHeaderProps) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
      <div className="flex min-w-0 flex-[1_1_320px] flex-col gap-2.5">
        <div className="flex items-center gap-3">
          <span aria-hidden="true" className="h-px w-5 bg-accent" />
          <span className="text-[11px] tracking-[.14em] text-secondary">{eyebrow}</span>
        </div>
        <h1 className="font-serif text-[40px] leading-[1.05] font-normal tracking-[-.03em]">
          {title}
        </h1>
        {subtitle ? <p className="text-[14px] leading-[1.55] text-secondary">{subtitle}</p> : null}
      </div>
      {actions}
    </div>
  )
}
