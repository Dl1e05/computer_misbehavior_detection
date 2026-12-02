import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Карта кампуса'

export const Route = createFileRoute('/_app/map')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="КАМПУС" title={TITLE} />,
})
