import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Инцидент'

function IncidentPage() {
  const { incidentId } = Route.useParams()
  return <PagePlaceholder eyebrow={`ИНЦИДЕНТ ${incidentId}`} title={TITLE} />
}

export const Route = createFileRoute('/_app/incidents/$incidentId')({
  staticData: { title: TITLE },
  component: IncidentPage,
})
