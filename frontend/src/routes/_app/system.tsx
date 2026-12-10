import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Состояние системы'

export const Route = createFileRoute('/_app/system')({
  beforeLoad: requireAccess('/system'),
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="АДМИНИСТРИРОВАНИЕ" title={TITLE} />,
})
