import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Уведомления'

export const Route = createFileRoute('/_app/notifications')({
  beforeLoad: requireAccess('/notifications'),
  staticData: { title: TITLE },
  component: () => (
    <PagePlaceholder
      eyebrow="СОБЫТИЯ"
      title={TITLE}
      description="Нужен API ленты уведомлений, счетчика непрочитанного и отметки уведомлений прочитанными."
    />
  ),
})
