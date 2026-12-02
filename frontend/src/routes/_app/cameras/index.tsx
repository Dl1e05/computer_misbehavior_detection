import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Камеры'

export const Route = createFileRoute('/_app/cameras/')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="ВИДЕОНАБЛЮДЕНИЕ" title={TITLE} />,
})
