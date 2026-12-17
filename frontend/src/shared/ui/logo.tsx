export function Logo() {
  return (
    <>
      <span
        aria-hidden="true"
        className="flex size-[29px] flex-none items-center justify-center border border-accent/70 text-[13px] leading-none text-accent"
      >
        C
      </span>
      <span className="flex flex-col gap-[3px]">
        <span className="text-[14px] leading-none font-bold tracking-[.17em]">CRIMETOR</span>
        <span className="text-[11px] leading-none tracking-[.15em] text-muted">КАМПУС</span>
      </span>
    </>
  )
}
