import { createFileRoute } from '@tanstack/react-router'
import { parseFeedFilters } from '@/entities/incident/feed-filters'
import { IncidentFeed } from '@/features/incident-feed/incident-feed'

const TITLE = 'Инциденты'

function IncidentsPage() {
  const filters = Route.useSearch()
  const navigate = Route.useNavigate()

  return (
    <IncidentFeed
      filters={filters}
      onFiltersChange={(patch) =>
        void navigate({ search: (prev) => ({ ...prev, ...patch }), replace: true })
      }
      onReset={() => void navigate({ search: {}, replace: true })}
    />
  )
}

export const Route = createFileRoute('/_app/incidents/')({
  staticData: { title: TITLE },
  validateSearch: parseFeedFilters,
  component: IncidentsPage,
})
