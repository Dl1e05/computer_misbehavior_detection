export function LoginScene() {
  return (
    <div
      aria-hidden="true"
      className="relative aspect-video w-full max-w-[840px] overflow-hidden border border-line bg-video"
    >
      <svg
        viewBox="0 0 800 450"
        preserveAspectRatio="xMidYMid slice"
        className="absolute top-0 left-0 block size-full"
      >
        <defs>
          <linearGradient id="login-wall" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#1b2631" />
            <stop offset="1" stopColor="#111923" />
          </linearGradient>
          <linearGradient id="login-floor" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#252a30" />
            <stop offset="1" stopColor="#101318" />
          </linearGradient>
          <linearGradient id="login-window" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#334a55" />
            <stop offset="1" stopColor="#9aa9a3" stopOpacity=".42" />
          </linearGradient>
          <linearGradient id="login-board" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#203a3a" />
            <stop offset="1" stopColor="#172c2d" />
          </linearGradient>
        </defs>
        <rect width="800" height="450" fill="#090d12" />
        <rect width="800" height="345" fill="url(#login-wall)" />
        <path d="M0 345H800V450H0Z" fill="url(#login-floor)" />
        <path d="M0 344H800" stroke="#59616a" strokeOpacity=".45" strokeWidth="1.5" />
        <path
          d="M0 374H800M0 409H800M0 435H800"
          stroke="#84878a"
          strokeOpacity=".08"
          strokeWidth="1"
        />
        <path
          d="M95 345 0 450M255 345 185 450M410 345 375 450M560 345 580 450M700 345 770 450"
          fill="none"
          stroke="#9b9b94"
          strokeOpacity=".09"
          strokeWidth="1"
        />
        <path d="M20 43H780" stroke="#71808a" strokeOpacity=".24" strokeWidth="1.5" />
        <path
          d="M30 52H182V221H30Z"
          fill="#0c141a"
          stroke="#64727a"
          strokeOpacity=".55"
          strokeWidth="5"
        />
        <rect x="38" y="60" width="136" height="153" fill="url(#login-window)" />
        <path d="M106 60V213M38 137H174" stroke="#a6b1b0" strokeOpacity=".5" strokeWidth="4" />
        <path
          d="M42 205 106 142 170 203M42 85 105 136"
          fill="none"
          stroke="#d2d3c8"
          strokeOpacity=".12"
          strokeWidth="1.5"
        />
        <path d="M217 113H469V267H217Z" fill="#121a1e" stroke="#3b474a" strokeWidth="4.5" />
        <rect x="225" y="121" width="235" height="138" fill="url(#login-board)" />
        <path d="M232 250H454" stroke="#d9ded3" strokeOpacity=".14" strokeWidth="1" />
        <path d="M241 133H365M241 147H318" stroke="#d9ded3" strokeOpacity=".07" strokeWidth="1" />
        <path d="M674 58H756V345H674Z" fill="#11171d" stroke="#47525a" strokeWidth="3.5" />
        <rect x="682" y="66" width="66" height="271" fill="#1b242c" />
        <path d="M695 66V337" stroke="#10151b" strokeWidth="2.5" />
        <circle cx="737" cy="206" r="3" fill="#a59a7b" />
        <path
          d="M104 343H287L274 365H91ZM305 341H476L466 361H295ZM502 345H636L645 364H511Z"
          fill="#161c22"
          stroke="#56616a"
          strokeOpacity=".45"
          strokeWidth="2.5"
        />
        <path
          d="M117 365V410M261 365V406M312 361V402M458 361V400M522 364V404M630 364V402"
          fill="none"
          stroke="#56616a"
          strokeOpacity=".45"
          strokeWidth="2.5"
        />
        <path
          d="M90 342H291M292 340.5H479M502 344.5H640"
          stroke="#93999a"
          strokeOpacity=".4"
          strokeWidth="3.5"
        />
        <g fill="#27333d" stroke="#d9ded3" strokeOpacity=".22" strokeWidth="1.5">
          <circle cx="548" cy="212" r="17" />
          <path d="M524 245Q548 232 568 244L574 306H520Z" />
          <circle cx="632" cy="222" r="17" />
          <path d="M612 252Q634 240 654 252L660 312H606Z" />
        </g>
        <g
          fill="none"
          stroke="#27333d"
          strokeWidth="13"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M534 306 522 350 514 382M558 306 580 346 594 380" />
          <path d="M566 250 604 262 618 258M528 252 508 280" strokeWidth="11" />
          <path d="M620 312 612 352 608 384M646 312 660 350 672 382" />
          <path d="M612 258 592 270M652 258 674 286" strokeWidth="11" />
        </g>
        <rect
          x="496"
          y="186"
          width="204"
          height="206"
          fill="none"
          stroke="#ef5148"
          strokeWidth="1.5"
        />
        <path
          d="M496 210V186H520M676 186H700V210M700 368V392H676M520 392H496V368"
          fill="none"
          stroke="#ef5148"
          strokeWidth="3.5"
        />
      </svg>

      <span className="absolute top-3 left-3 border border-line bg-overlay px-2.5 py-1.5 text-[11px] leading-[1.2] tracking-[.06em] text-ink">
        A-214-01 / Ауд. 214
      </span>
      <span className="absolute top-3 right-3 flex items-center gap-2 border border-line bg-overlay px-2.5 py-1.5 text-[11px] leading-[1.2] tracking-[.14em] text-ink">
        <span className="size-1.5 rounded-dot bg-accent shadow-glow" />
        <span>LIVE</span>
      </span>
      <span className="absolute bottom-3 left-3 border border-line bg-overlay px-2.5 py-1.5 text-[11px] leading-[1.2] tracking-[.04em] text-ink-soft tabular-nums">
        26.11.2026 14:32:08
      </span>
      <span className="absolute bottom-[58.7%] left-[62%] bg-accent px-2 py-1 text-[12px] leading-[14px] font-semibold whitespace-nowrap text-bg">
        Драка 93%
      </span>
      <span className="absolute bottom-[13.8%] left-[62.6%] bg-overlay px-[7px] py-[3px] text-[11px] leading-[14px] whitespace-nowrap text-ink-soft">
        Трек 17 / Трек 21
      </span>
    </div>
  )
}
