import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { CreateCameraPage } from '@/features/admin-cameras/create-camera-page'

export const Route = createFileRoute('/_app/admin/cameras/new')({
  beforeLoad: requireAccess('/admin/cameras'),
  staticData: { title: 'Добавить камеру' },
  component: CreateCameraPage,
})
