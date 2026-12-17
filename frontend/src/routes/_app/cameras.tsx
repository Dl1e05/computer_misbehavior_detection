import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'

export const Route = createFileRoute('/_app/cameras')({
  beforeLoad: requireAccess('/cameras'),
})
