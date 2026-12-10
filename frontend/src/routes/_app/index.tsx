import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { Overview } from '@/features/dashboard/overview'

const TITLE = 'Обзор'

export const Route = createFileRoute('/_app/')({
  beforeLoad: requireAccess('/'),
  staticData: { title: TITLE },
  component: Overview,
})
