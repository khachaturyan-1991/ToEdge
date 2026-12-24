import { RotateCcw } from "lucide-react"
import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import { Button } from "@/components/ui/button"
import { Field, FieldContent, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { ConfigField } from "@/lib/types"
import { cn } from "@/lib/utils"

import { describeDefault, fieldText, type OnFieldChange } from "./fields"
import { usePendingSaves } from "./pending-saves"
import { ScriptFileControl } from "./script-section"

type ControlContext = {
  slug: string
  disabled: boolean
  onChange: OnFieldChange
  /** Changes whenever settings that feed the generated model script change. */
  scriptRefreshKey?: string
}

/** The vendor's declarative settings as a form with as many columns as fit. */
export function FieldGrid({ fields, ...context }: { fields: ConfigField[] } & ControlContext) {
  return (
    <FieldGroup>
      <div className="grid grid-cols-1 gap-x-6 gap-y-5 @lg/field-group:grid-cols-2 @4xl/field-group:grid-cols-3">
        {fields.map((f) => (
          <ConfigFieldControl key={f.key} field={f} {...context} />
        ))}
      </div>
    </FieldGroup>
  )
}

function ConfigFieldControl({ field, ...context }: { field: ConfigField } & ControlContext) {
  const id = `field-${field.key.replaceAll(".", "-")}`
  const { disabled, onChange } = context
  const fieldDisabled = disabled || Boolean(field.disabled)
  const invalid = field.warning ? true : undefined
  const reset = field.modified && <ResetButton field={field} disabled={fieldDisabled} onChange={onChange} />
  const notes = (
    <>
      {field.help && <FieldDescription>{field.help}</FieldDescription>}
      {field.warning && (
        <p role="status" className="text-warning text-xs">
          {field.warning}
        </p>
      )}
    </>
  )

  if (field.type === "checkbox") {
    const checkedValue = field.checked_value ?? true
    const uncheckedValue = field.unchecked_value ?? false
    return (
      <Field orientation="horizontal" data-invalid={invalid} className="items-start">
        <FieldContent>
          <FieldLabel htmlFor={id}>{field.label}</FieldLabel>
          {notes}
        </FieldContent>
        {reset}
        <Switch
          id={id}
          checked={field.value === checkedValue}
          disabled={fieldDisabled}
          onCheckedChange={(on) => onChange(field.key, on ? checkedValue : uncheckedValue)}
        />
      </Field>
    )
  }

  return (
    <Field data-invalid={invalid} className={cn(field.type === "file" && "col-span-full")}>
      <div className="flex min-h-6 items-center justify-between gap-2">
        <FieldLabel htmlFor={id}>
          {field.label}
          {!field.required && <span className="text-muted-foreground font-normal">(optional)</span>}
        </FieldLabel>
        {reset}
      </div>
      <FieldInput id={id} field={field} {...context} disabled={fieldDisabled} />
      {notes}
    </Field>
  )
}

function ResetButton({ field, disabled, onChange }: { field: ConfigField; disabled: boolean; onChange: OnFieldChange }) {
  const defaultText = describeDefault(field)
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="xs"
          className="text-primary-text hover:text-primary-text"
          disabled={disabled}
          onClick={() => onChange(field.key, field.default)}
          aria-label={`${field.label} was changed. Reset to its default, ${defaultText}`}
        >
          <RotateCcw /> Reset
        </Button>
      </TooltipTrigger>
      <TooltipContent>
        Default: <span className="font-mono">{defaultText}</span>
      </TooltipContent>
    </Tooltip>
  )
}

function FieldInput({ id, field, slug, disabled, onChange, scriptRefreshKey = "" }: { id: string; field: ConfigField } & ControlContext) {
  switch (field.type) {
    case "select":
      return <SelectControl id={id} className="w-full" field={field} disabled={disabled} onChange={onChange} />
    case "slider":
      return <SliderControl id={id} field={field} disabled={disabled} onChange={onChange} />
    case "file":
      return <ScriptFileControl slug={slug} field={field} disabled={disabled} refreshKey={scriptRefreshKey} />
    default:
      return <TextControl id={id} field={field} disabled={disabled} onChange={onChange} numeric={field.type === "number"} />
  }
}

const SAVE_DELAY_MS = 500

/** Text/number input that saves after typing pauses or on blur, and follows server-side changes otherwise. */
function TextControl({ id, field, disabled, onChange, numeric }: { id: string; field: ConfigField; disabled: boolean; onChange: OnFieldChange; numeric?: boolean }) {
  const { registerFlusher } = usePendingSaves()
  const serverText = fieldText(field.value)
  const [text, setText] = useState(serverText)
  const [editing, setEditing] = useState(false)
  const [rangeError, setRangeError] = useState<string | null>(null)
  const [lastServerText, setLastServerText] = useState(serverText)
  const timer = useRef<number | undefined>(undefined)
  const latestTextRef = useRef(serverText)
  const editingRef = useRef(false)
  const serverTextRef = useRef(serverText)

  // Follow server-side changes (e.g. dependent field updates) unless the user is mid-edit.
  if (serverText !== lastServerText) {
    setLastServerText(serverText)
    if (!editing) {
      setText(serverText)
      setRangeError(null)
    }
  }

  useEffect(() => {
    serverTextRef.current = serverText
    if (!editingRef.current) {
      latestTextRef.current = serverText
    }
  }, [serverText])

  const commit = useCallback(
    (next: string): boolean => {
      window.clearTimeout(timer.current)
      editingRef.current = false
      setEditing(false)
      if (next === serverTextRef.current) {
        setRangeError(null)
        return true
      }
      if (numeric) {
        if (next.trim() === "") {
          if (!field.required) {
            setRangeError(null)
            onChange(field.key, null)
            return true
          }
          setRangeError("Value is required.")
          return false
        }
        const n = Number(next)
        if (Number.isNaN(n)) {
          setRangeError("Enter a valid number.")
          return false
        }
        if ((field.min != null && n < field.min) || (field.max != null && n > field.max)) {
          const minText = field.min ?? "-∞"
          const maxText = field.max ?? "∞"
          setRangeError(`Must be between ${minText} and ${maxText}.`)
          return false
        }
        setRangeError(null)
        onChange(field.key, n)
      } else {
        setRangeError(null)
        onChange(field.key, next)
      }
      return true
    },
    [field.key, field.max, field.min, field.required, numeric, onChange],
  )

  // Leaving the tab mid-edit removes the input before it blurs, so save what was typed.
  const commitRef = useRef(commit)
  useEffect(() => {
    commitRef.current = commit
  }, [commit])
  useEffect(
    () => () => {
      window.clearTimeout(timer.current)
      if (editingRef.current) commitRef.current(latestTextRef.current)
    },
    [],
  )

  useEffect(() => {
    return registerFlusher(field.key, () => {
      if (!editingRef.current) return true
      return commit(latestTextRef.current)
    })
  }, [commit, field.key, registerFlusher])

  return (
    <div className="space-y-1.5">
      <Input
        id={id}
        type={numeric ? "number" : "text"}
        inputMode={numeric ? "decimal" : undefined}
        min={numeric && field.min != null ? field.min : undefined}
        max={numeric && field.max != null ? field.max : undefined}
        step={numeric ? (field.step ?? "any") : undefined}
        placeholder={field.placeholder ?? undefined}
        value={text}
        disabled={disabled}
        aria-invalid={field.warning || rangeError ? true : undefined}
        onChange={(e) => {
          const next = e.target.value
          latestTextRef.current = next
          editingRef.current = true
          setText(next)
          setEditing(true)
          window.clearTimeout(timer.current)
          timer.current = window.setTimeout(() => commit(next), SAVE_DELAY_MS)
        }}
        onBlur={() => editingRef.current && commit(latestTextRef.current)}
      />
      {rangeError && (
        <p role="alert" className="text-destructive text-xs">
          {rangeError}
        </p>
      )}
    </div>
  )
}

/** Select for a config field; pass `aria-label` where no visible label is rendered. */
export function SelectControl({
  field,
  disabled,
  onChange,
  ...triggerProps
}: {
  field: ConfigField
  disabled: boolean
  onChange: OnFieldChange
} & Pick<React.ComponentProps<typeof SelectTrigger>, "id" | "className" | "title" | "aria-label">) {
  // Option values can be numbers or booleans; Radix Select needs strings, so key them by index.
  const keyed = useMemo(() => field.options.map((o, i) => ({ ...o, id: String(i) })), [field.options])
  const current = keyed.find((o) => o.value === field.value || (o.value === "" && field.value == null))?.id
  return (
    <Select
      value={current}
      disabled={disabled}
      onValueChange={(v) => {
        const opt = keyed.find((o) => o.id === v)
        if (opt) onChange(field.key, opt.value)
      }}
    >
      <SelectTrigger {...triggerProps}>
        <SelectValue placeholder={field.value == null ? "Select…" : String(field.value)} />
      </SelectTrigger>
      <SelectContent>
        {keyed.map((o) => (
          <SelectItem key={o.id} value={o.id}>
            {o.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

function SliderControl({ id, field, disabled, onChange }: { id: string; field: ConfigField; disabled: boolean; onChange: OnFieldChange }) {
  const min = field.min ?? 0
  const max = field.max ?? 10
  const step = field.step ?? 1
  const serverValue = Number(field.value ?? min)
  const [value, setValue] = useState(serverValue)
  const [lastServerValue, setLastServerValue] = useState(serverValue)
  if (serverValue !== lastServerValue) {
    setLastServerValue(serverValue)
    setValue(serverValue)
  }
  const ticks = Array.from({ length: Math.floor((max - min) / step) + 1 }, (_, i) => min + i * step)

  return (
    <div className="space-y-3">
      <Slider
        id={id}
        min={min}
        max={max}
        step={step}
        value={[value]}
        disabled={disabled}
        aria-label={field.label}
        onValueChange={([v]) => setValue(v)}
        onValueCommit={([v]) => v !== serverValue && onChange(field.key, v)}
      />
      {ticks.length <= 8 && (
        <div className="text-muted-foreground flex justify-between px-1 text-xs tabular-nums" aria-hidden>
          {ticks.map((t) => (
            <span key={t} className={cn(t === value && "text-primary-text font-medium")}>
              {t}
            </span>
          ))}
        </div>
      )}
      <p className="text-xs font-medium">{field.level_labels[String(value)] ?? value}</p>
    </div>
  )
}
