import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Уведомления'

export const Route = createFileRoute('/_app/notifications')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="СОБЫТИЯ" title={TITLE} />,
})
