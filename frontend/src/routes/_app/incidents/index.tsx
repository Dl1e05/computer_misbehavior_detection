import { createFileRoute } from '@tanstack/react-router'
import { IncidentFeed } from '@/features/incident-feed/incident-feed'

const TITLE = 'Инциденты'

export const Route = createFileRoute('/_app/incidents/')({
  staticData: { title: TITLE },
  component: IncidentFeed,
})
