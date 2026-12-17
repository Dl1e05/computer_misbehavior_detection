import { createFileRoute } from '@tanstack/react-router'
import { CameraPage } from '@/features/camera-page/camera-page'

function CameraRoute() {
  const { cameraId } = Route.useParams()
  return <CameraPage code={cameraId} />
}

export const Route = createFileRoute('/_app/cameras/$cameraId')({
  staticData: { title: 'Камера' },
  component: CameraRoute,
})
