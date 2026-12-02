import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Правила реагирования'

export const Route = createFileRoute('/_app/admin/escalations')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="АДМИНИСТРИРОВАНИЕ" title={TITLE} />,
})
