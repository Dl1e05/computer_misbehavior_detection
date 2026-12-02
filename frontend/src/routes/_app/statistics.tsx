import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Статистика'

export const Route = createFileRoute('/_app/statistics')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="АНАЛИТИКА" title={TITLE} />,
})
