import clsx from 'clsx'
import {
  setAlertSoundMuted,
  unlockAlertSound,
  useAlertSoundState,
} from '@/shared/audio/alert-sound'
import { VolumeIcon, VolumeOffIcon } from '@/shared/ui/icons/icons'

export function SoundControls() {
  const { muted, blocked } = useAlertSoundState()
  const Icon = muted ? VolumeOffIcon : VolumeIcon

  return (
    <div className="flex items-center gap-2">
      <span role="status">
        {blocked && !muted ? (
          <button
            type="button"
            onClick={unlockAlertSound}
            className="min-h-10 cursor-pointer border border-amber-line bg-amber-tint px-3 text-[13px] font-medium text-amber hover:border-amber"
          >
            Включите звук
          </button>
        ) : null}
      </span>
      <button
        type="button"
        aria-pressed={!muted}
        aria-label="Звук оповещений"
        title={muted ? 'Звук выключен' : 'Звук включен'}
        onClick={() => setAlertSoundMuted(!muted)}
        className={clsx(
          'flex size-10 flex-none cursor-pointer items-center justify-center border border-field hover:border-ink',
          muted ? 'text-muted' : 'text-ink',
        )}
      >
        <Icon />
      </button>
    </div>
  )
}
