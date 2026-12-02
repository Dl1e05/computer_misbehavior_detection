import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Камера'

function CameraPage() {
  const { cameraId } = Route.useParams()
  return <PagePlaceholder eyebrow="КАМЕРА" title={TITLE} subtitle={cameraId} />
}

export const Route = createFileRoute('/_app/cameras/$cameraId')({
  staticData: { title: TITLE },
  component: CameraPage,
})
