import type { ReactNode } from 'react'
import { EmptyState } from './empty-state'
import { PageHeader } from './page-header'

interface PagePlaceholderProps {
  eyebrow: string
  title: string
  subtitle?: ReactNode
}

export function PagePlaceholder({ eyebrow, title, subtitle }: PagePlaceholderProps) {
  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-8">
      <PageHeader eyebrow={eyebrow} title={title} subtitle={subtitle} />
      <EmptyState
        title="Раздел в разработке"
        description="Эта страница появится в следующих версиях интерфейса."
      />
    </div>
  )
}
