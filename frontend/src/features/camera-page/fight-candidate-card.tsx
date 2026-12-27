import { Link } from '@tanstack/react-router'
import { CloseIcon } from '@/shared/ui/icons/icons'
import type { FightCandidate } from './use-fight-candidate'

interface FightCandidateCardProps {
  candidate: FightCandidate
  onClose: () => void
}

export function FightCandidateCard({ candidate, onClose }: FightCandidateCardProps) {
  return (
    <article
      role="status"
      className="absolute top-12 left-3 flex w-[min(20rem,calc(100%-1.5rem))] items-start gap-3 border border-accent-line bg-overlay p-3"
    >
      {candidate.shot ? (
        <img
          src={candidate.shot}
          alt="Участник драки, кадр из эфира"
          className="size-24 flex-none border border-accent object-cover"
        />
      ) : null}
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <p className="text-[11px] tracking-[.14em] text-accent-soft">УЧАСТНИК ДРАКИ</p>
        <p className="text-[16px] leading-[1.3] font-semibold break-words text-ink">
          {candidate.label}
        </p>
        <p className="text-[12px] leading-[1.4] text-secondary">
          Похож по базе лиц, личность не подтверждена
        </p>
        <Link
          to="/incidents/$incidentId"
          params={{ incidentId: candidate.incidentId }}
          className="mt-1 self-start text-[13px] font-medium text-ink underline decoration-accent-line underline-offset-4 hover:text-accent-soft"
        >
          Открыть инцидент
        </Link>
      </div>
      <button
        type="button"
        aria-label="Закрыть карточку участника"
        onClick={onClose}
        className="flex size-8 flex-none cursor-pointer items-center justify-center text-secondary hover:text-ink"
      >
        <CloseIcon />
      </button>
    </article>
  )
}
