import { useCallback } from "react"
import { useSearchParams } from "react-router"

const RUN_PARAM = "run"

/** The run shown in the global details sheet lives in `?run=<id>`, so any view can link to it. */
export function useRunParam() {
  const [params, setParams] = useSearchParams()
  const runId = params.get(RUN_PARAM)

  const openRun = useCallback(
    (id: string) =>
      setParams((prev) => {
        const next = new URLSearchParams(prev)
        next.set(RUN_PARAM, id)
        return next
      }),
    [setParams],
  )
  const closeRun = useCallback(
    () =>
      setParams((prev) => {
        const next = new URLSearchParams(prev)
        next.delete(RUN_PARAM)
        return next
      }),
    [setParams],
  )
  return { runId, openRun, closeRun }
}
