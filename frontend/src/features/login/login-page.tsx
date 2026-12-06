import { Logo } from '@/shared/ui/logo'
import { LoginForm } from './login-form'
import { LoginScene } from './login-scene'

export function LoginPage({ incidentId }: { incidentId?: string }) {
  return (
    <div className="flex min-h-screen flex-wrap bg-bg font-sans text-ink">
      <section
        aria-label="О системе"
        className="flex min-w-0 flex-[999_1_560px] flex-col justify-center gap-9 px-[clamp(24px,4vw,64px)] py-12"
      >
        <LoginScene />

        <div className="flex max-w-[640px] flex-col gap-4">
          <div className="flex items-center gap-[13px]">
            <span aria-hidden="true" className="h-px w-6 bg-accent" />
            <span className="text-[11px] tracking-[.18em] text-secondary">
              МОНИТОРИНГ УЧЕБНЫХ ПРОСТРАНСТВ
            </span>
          </div>
          <p className="max-w-[13em] font-serif text-[clamp(32px,3.6vw,48px)] leading-[1.05] font-normal tracking-[-.03em] text-balance">
            Инцидент виден раньше, чем о нем сообщат.
          </p>
        </div>
      </section>

      <section
        aria-label="Вход"
        className="flex min-w-0 flex-[1_1_480px] flex-col items-center border-l border-line bg-panel px-[clamp(24px,4vw,56px)] py-10"
      >
        <div className="flex w-full max-w-[400px] flex-[1_1_auto] flex-col justify-between gap-10">
          <div className="flex items-center gap-[11px]">
            <Logo />
          </div>

          <LoginForm incidentId={incidentId} />

          <p className="border-t border-line pt-4 text-[11px] tracking-[.1em] text-muted">
            Crimetor / Защищенное соединение / v1.0
          </p>
        </div>
      </section>
    </div>
  )
}
