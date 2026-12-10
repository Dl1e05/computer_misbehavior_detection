import type { ReactNode } from 'react'
import { EmptyState } from './empty-state'
import { PageHeader } from './page-header'

interface PagePlaceholderProps {
  eyebrow: string
  title: string
  subtitle?: ReactNode
  description?: ReactNode
}

export function PagePlaceholder({
  eyebrow,
  title,
  subtitle,
  description = 'Для этого раздела еще не подключен API.',
}: PagePlaceholderProps) {
  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-8">
      <PageHeader eyebrow={eyebrow} title={title} subtitle={subtitle} />
      <EmptyState title="Ждет подключения API" description={description} />
    </div>
  )
}
