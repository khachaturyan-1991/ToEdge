/** The ToEdge mark: a joined T and E whose middle arm is a chip. The letters take the text colour. */
export function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="3 3 26 26" className={className} aria-hidden>
      <path
        fill="currentColor"
        d="M5 4h22a1 1 0 0 1 1 1v4a1 1 0 0 1-1 1H16v12.5a.5.5 0 0 0 .5.5H27a1 1 0 0 1 1 1v4a1 1 0 0 1-1 1H13a3 3 0 0 1-3-3V10H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"
      />
      <rect x="19" y="13.5" width="6" height="6" rx="1" className="fill-primary" />
    </svg>
  )
}
