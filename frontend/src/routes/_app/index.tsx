import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Обзор'

export const Route = createFileRoute('/_app/')({
  beforeLoad: requireAccess('/'),
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="ОПЕРАТИВНАЯ СВОДКА" title={TITLE} />,
})
