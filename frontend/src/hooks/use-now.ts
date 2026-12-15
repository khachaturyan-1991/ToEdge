import { useEffect, useState } from "react"

/** Current time in unix seconds, ticking every second while `active` (otherwise frozen at the last tick). */
export function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    if (!active) return
    const tick = () => setNow(Date.now() / 1000)
    const id = window.setInterval(tick, 1000)
    const first = window.setTimeout(tick, 0)
    return () => {
      window.clearInterval(id)
      window.clearTimeout(first)
    }
  }, [active])
  return now
}
