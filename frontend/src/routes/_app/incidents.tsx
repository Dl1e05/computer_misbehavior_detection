import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'

export const Route = createFileRoute('/_app/incidents')({
  beforeLoad: requireAccess('/incidents'),
})
