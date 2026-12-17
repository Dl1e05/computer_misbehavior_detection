import { createFileRoute } from '@tanstack/react-router'
import { requireAccess } from '@/app/access'
import { EditCameraPage } from '@/features/admin-cameras/edit-camera-page'

export const Route = createFileRoute('/_app/admin/cameras/$cameraId')({
  beforeLoad: requireAccess('/admin/cameras'),
  staticData: { title: 'Настроить камеру' },
  component: CameraRoute,
})

function CameraRoute() {
  const { cameraId } = Route.useParams()
  return <EditCameraPage cameraId={cameraId} />
}
