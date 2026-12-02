import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Инциденты'

export const Route = createFileRoute('/_app/incidents/')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="ЖУРНАЛ" title={TITLE} />,
})
