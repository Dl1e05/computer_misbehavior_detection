import { createFileRoute, Link } from '@tanstack/react-router'
import { CAMERAS_PLACEHOLDER } from '@/entities/camera/cameras-placeholder'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Камеры'

function CamerasPage() {
  return (
    <>
      <PagePlaceholder eyebrow="ВИДЕОНАБЛЮДЕНИЕ" title={TITLE} />
      <nav aria-label="Тестовые камеры" className="flex w-full max-w-[1296px] flex-col gap-3">
        <span className="text-[11px] tracking-[.14em] text-secondary">ТЕСТОВЫЕ КАМЕРЫ</span>
        <ul className="flex flex-col">
          {CAMERAS_PLACEHOLDER.map((camera) => (
            <li key={camera.code} className="-mt-px">
              <Link
                to="/cameras/$cameraId"
                params={{ cameraId: camera.code }}
                className="flex min-h-11 flex-wrap items-center justify-between gap-x-4 border border-line bg-card px-4 py-2 text-[14px]"
              >
                <span>{camera.name}</span>
                <span className="text-secondary tabular-nums">{camera.code}</span>
              </Link>
            </li>
          ))}
        </ul>
      </nav>
    </>
  )
}

export const Route = createFileRoute('/_app/cameras/')({
  staticData: { title: TITLE },
  component: CamerasPage,
})
