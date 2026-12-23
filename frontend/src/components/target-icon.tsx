import { createElement } from "react"

import { targetIcon } from "@/lib/targets"

export function TargetIcon({ slug, className }: { slug: string; className?: string }) {
  return createElement(targetIcon(slug), { className, "aria-hidden": true })
}
