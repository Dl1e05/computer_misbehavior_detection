import { createFileRoute } from '@tanstack/react-router'
import { IncidentDetail } from '@/features/incident-detail/incident-detail'

const TITLE = 'Инцидент'

function IncidentPage() {
  const { incidentId } = Route.useParams()
  return <IncidentDetail key={incidentId} incidentId={incidentId} />
}

export const Route = createFileRoute('/_app/incidents/$incidentId')({
  staticData: { title: TITLE },
  component: IncidentPage,
})
