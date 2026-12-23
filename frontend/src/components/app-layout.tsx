import { useState } from "react"
import { Link, Outlet, useMatches } from "react-router"

import { AppSidebar } from "@/components/app-sidebar"
import { CommandMenu, CommandMenuTrigger } from "@/components/command-menu"
import { ThemeToggle } from "@/components/theme-toggle"
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from "@/components/ui/breadcrumb"
import { SidebarInset, SidebarProvider, SidebarTrigger } from "@/components/ui/sidebar"
import { RunDetailSheet } from "@/features/runs/run-detail-sheet"
import { useExportNotifications } from "@/hooks/use-export-notifications"
import { targetMeta } from "@/lib/targets"

/** Route `handle`: the page's own crumb and, for nested pages, the page above it. */
export type RouteHandle = { crumb: string; parent?: { to: string; label: string } }

function HeaderBreadcrumb() {
  const match = useMatches().findLast((m) => (m.handle as RouteHandle | undefined)?.crumb)
  const handle = match?.handle as RouteHandle | undefined
  const slug = match?.params.slug
  const label = (slug && targetMeta(slug)?.title) || handle?.crumb || "ToEdge"

  // Top-level pages already carry their name as the title.
  if (!handle?.parent) return null

  return (
    <Breadcrumb className="min-w-0">
      <BreadcrumbList className="flex-nowrap">
        <BreadcrumbItem>
          <BreadcrumbLink asChild>
            <Link to={handle.parent.to}>{handle.parent.label}</Link>
          </BreadcrumbLink>
        </BreadcrumbItem>
        <BreadcrumbSeparator />
        <BreadcrumbItem className="min-w-0">
          <BreadcrumbPage className="truncate">{label}</BreadcrumbPage>
        </BreadcrumbItem>
      </BreadcrumbList>
    </Breadcrumb>
  )
}

export function AppLayout() {
  const [commandOpen, setCommandOpen] = useState(false)
  useExportNotifications()

  return (
    <SidebarProvider>
      <AppSidebar />
      <SidebarInset className="min-w-0">
        <header className="bg-background/80 sticky top-0 z-10 flex h-14 shrink-0 items-center gap-3 px-4 backdrop-blur md:pr-6">
          <SidebarTrigger className="-ml-1" />
          <HeaderBreadcrumb />
          <div className="ml-auto flex items-center gap-2">
            <CommandMenuTrigger onOpen={() => setCommandOpen(true)} />
            <ThemeToggle />
          </div>
        </header>
        <div className="w-full flex-1 px-4 pt-2 pb-6 md:pr-6">
          <Outlet />
        </div>
        <RunDetailSheet />
        <CommandMenu open={commandOpen} onOpenChange={setCommandOpen} />
      </SidebarInset>
    </SidebarProvider>
  )
}
