function pad(value: number, length = 2): string {
  return String(value).padStart(length, '0')
}

// An ISO instant as the local "YYYY-MM-DDTHH:mm" string that <input type="datetime-local"> uses
export function toDateTimeLocalValue(iso: string | undefined): string {
  if (iso === undefined) return ''
  const date = new Date(iso)
  const day = `${pad(date.getFullYear(), 4)}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
  return `${day}T${pad(date.getHours())}:${pad(date.getMinutes())}`
}

// The local input value as a UTC ISO instant, which carries the timezone the backend requires
export function fromDateTimeLocalValue(value: string): string | undefined {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? undefined : date.toISOString()
}
