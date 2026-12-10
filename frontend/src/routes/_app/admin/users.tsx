import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Пользователи и роли'

export const Route = createFileRoute('/_app/admin/users')({
  beforeLoad: requireAccess('/admin/users'),
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="АДМИНИСТРИРОВАНИЕ" title={TITLE} />,
})
