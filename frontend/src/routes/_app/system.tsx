import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Состояние системы'

export const Route = createFileRoute('/_app/system')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="АДМИНИСТРИРОВАНИЕ" title={TITLE} />,
})
