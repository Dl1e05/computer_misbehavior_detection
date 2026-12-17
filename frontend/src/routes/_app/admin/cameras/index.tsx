import { createFileRoute } from '@tanstack/react-router'
import { AdminCamerasPage } from '@/features/admin-cameras/admin-cameras-page'

export const Route = createFileRoute('/_app/admin/cameras/')({
  staticData: { title: 'Камеры' },
  component: AdminCamerasPage,
})
