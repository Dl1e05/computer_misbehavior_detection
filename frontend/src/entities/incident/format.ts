const INCIDENT_TIME_FORMATTER = new Intl.DateTimeFormat('ru-RU', {
  dateStyle: 'medium',
  timeStyle: 'short',
})

export function formatIncidentTime(value: string): string {
  return INCIDENT_TIME_FORMATTER.format(new Date(value))
}
