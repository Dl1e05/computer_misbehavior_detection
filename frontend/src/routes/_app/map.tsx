import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Карта кампуса'

export const Route = createFileRoute('/_app/map')({
  beforeLoad: requireAccess('/map'),
  staticData: { title: TITLE },
  component: () => (
    <PagePlaceholder
      eyebrow="КАМПУС"
      title={TITLE}
      description="Нужны данные плана кампуса и корпусов с привязкой камер и зон к координатам или планам этажей."
    />
  ),
})
