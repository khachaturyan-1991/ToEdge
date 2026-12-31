import { createContext, useCallback, useContext, useRef, useState } from "react"
import { toast } from "sonner"

type Flusher = () => boolean

interface PendingSavesContextValue {
  saving: boolean
  saveField: (key: string, value: unknown) => void
  registerFlusher: (id: string, flush: Flusher) => () => void
  flushAndWait: () => Promise<boolean>
}

const NOOP_CONTEXT: PendingSavesContextValue = {
  saving: false,
  saveField: () => {},
  registerFlusher: () => () => {},
  flushAndWait: async () => true,
}

const PendingSavesContext = createContext<PendingSavesContextValue>(NOOP_CONTEXT)

/** Coordinates debounced field flushes and in-flight config saves so exports never race stale edits. */
export function PendingSavesProvider({
  mutateField,
  children,
}: {
  mutateField: (key: string, value: unknown) => Promise<unknown>
  children: React.ReactNode
}) {
  const flushersRef = useRef(new Map<string, Flusher>())
  const inFlightRef = useRef(new Set<Promise<boolean>>())
  const [inFlightCount, setInFlightCount] = useState(0)

  const registerFlusher = useCallback((id: string, flush: Flusher) => {
    flushersRef.current.set(id, flush)
    return () => {
      flushersRef.current.delete(id)
    }
  }, [])

  const saveField = useCallback(
    (key: string, value: unknown) => {
      const outcome = mutateField(key, value).then(
        () => true,
        () => false,
      )
      inFlightRef.current.add(outcome)
      setInFlightCount(inFlightRef.current.size)
      void outcome.finally(() => {
        inFlightRef.current.delete(outcome)
        setInFlightCount(inFlightRef.current.size)
      })
    },
    [mutateField],
  )

  const flushAndWait = useCallback(async (): Promise<boolean> => {
    let valid = true
    for (const flush of Array.from(flushersRef.current.values())) {
      if (!flush()) valid = false
    }
    if (!valid) {
      toast.error("Fix invalid settings before continuing")
      return false
    }
    while (inFlightRef.current.size > 0) {
      const pending = Array.from(inFlightRef.current)
      const outcomes = await Promise.all(pending)
      if (outcomes.some((ok) => !ok)) {
        return false
      }
    }
    return true
  }, [])

  return (
    <PendingSavesContext.Provider value={{ saving: inFlightCount > 0, saveField, registerFlusher, flushAndWait }}>
      {children}
    </PendingSavesContext.Provider>
  )
}

export function usePendingSaves() {
  return useContext(PendingSavesContext)
}
