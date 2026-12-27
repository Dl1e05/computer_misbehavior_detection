import { useState } from 'react'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, responseErrorMessage } from '@/shared/api/request-error'
import { Button } from '@/shared/ui/button'

// The link is short-lived (SIGNED_LINK_TTL_SECONDS) and goes in the video's
// src: a <video> request carries no bearer token. Asked for only on click,
// as every issued link is an audited clip access (BE-FR-55).
async function fetchClipUrl(incidentId: string): Promise<string> {
  const result = await apiClient.GET('/api/v1/incidents/{incident_id}/clip', {
    params: { path: { incident_id: incidentId } },
  })
  if (!result.response.ok || result.data === undefined) {
    throw new ApiResponseError(result.response.status)
  }
  return result.data.url
}

export function ClipPlayer({ incidentId }: { incidentId: string }) {
  const [url, setUrl] = useState<string>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string>()
  // A seek after the link expired is refused: get a new link once, then stop.
  const [renewed, setRenewed] = useState(false)

  async function load(renew: boolean) {
    setLoading(true)
    setError(undefined)
    try {
      setUrl(await fetchClipUrl(incidentId))
      setRenewed(renew)
    } catch (caught) {
      setUrl(undefined)
      setError(responseErrorMessage(caught, 'Не удалось получить видеофрагмент.'))
    } finally {
      setLoading(false)
    }
  }

  if (url === undefined) {
    return (
      <div className="flex flex-col gap-3 py-5">
        <div>
          <Button variant="secondary" disabled={loading} onClick={() => void load(false)}>
            {loading ? 'Загрузка…' : 'Смотреть видеофрагмент'}
          </Button>
        </div>
        {error ? (
          <p role="alert" className="text-[14px] text-accent-soft">
            {error}
          </p>
        ) : null}
      </div>
    )
  }

  return (
    <div className="flex flex-col gap-3 py-5">
      <video
        key={url}
        src={url}
        controls
        autoPlay
        muted
        playsInline
        className="aspect-video w-full bg-black"
        onError={() => {
          if (!renewed) void load(true)
          else setError('Видеофрагмент не воспроизводится. Обновите карточку.')
        }}
      >
        Браузер не поддерживает воспроизведение видео.
      </video>
      {error ? (
        <p role="alert" className="text-[14px] text-accent-soft">
          {error}
        </p>
      ) : null}
    </div>
  )
}
