import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { SystemPage } from '@/features/system/system-page'

const TITLE = 'Состояние системы'

export const Route = createFileRoute('/_app/system')({
  beforeLoad: requireAccess('/system'),
  staticData: { title: TITLE },
  component: SystemPage,
})
