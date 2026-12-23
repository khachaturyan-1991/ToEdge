import { History, LayoutDashboard, Package } from "lucide-react"
import { NavLink, useLocation } from "react-router"

import { Logo } from "@/components/logo"
import { StatusIndicator } from "@/components/status-indicator"
import { TargetIcon } from "@/components/target-icon"
import {
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
} from "@/components/ui/sidebar"
import { useVendors } from "@/hooks/queries"

const NAV = [
  { to: "/", label: "Targets", icon: LayoutDashboard, end: true },
  { to: "/history", label: "History", icon: History, end: false, also: "/compare" },
  { to: "/sdks", label: "Manage SDKs", icon: Package, end: false },
]

/** The current page is marked by its background and an accent-coloured icon. */
const ACTIVE_ICON = "data-active:[&_svg]:text-primary-text"

export function AppSidebar() {
  const { pathname } = useLocation()
  const { data: vendors } = useVendors()
  const readyVendors = (vendors ?? []).filter((v) => v.enabled && v.ready)

  return (
    <Sidebar variant="floating" collapsible="icon">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton size="lg" asChild tooltip="ToEdge">
              <NavLink to="/">
                <Logo className="m-0.5 size-7! shrink-0" />
                <span className="font-heading text-lg font-medium tracking-tight">ToEdge</span>
              </NavLink>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupContent>
            <SidebarMenu>
              {NAV.map((item) => {
                const active = item.end
                  ? pathname === item.to
                  : pathname.startsWith(item.to) || Boolean(item.also && pathname.startsWith(item.also))
                return (
                  <SidebarMenuItem key={item.to}>
                    <SidebarMenuButton asChild isActive={active} tooltip={item.label} className={ACTIVE_ICON}>
                      <NavLink to={item.to} end={item.end}>
                        <item.icon aria-hidden />
                        <span>{item.label}</span>
                      </NavLink>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                )
              })}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>

        {readyVendors.length > 0 && (
          <SidebarGroup>
            <SidebarGroupLabel>Workspaces</SidebarGroupLabel>
            <SidebarGroupContent>
              <SidebarMenu>
                {readyVendors.map((v) => (
                  <SidebarMenuItem key={v.slug}>
                    <SidebarMenuButton asChild isActive={pathname === `/vendors/${v.slug}`} tooltip={v.title} className={ACTIVE_ICON}>
                      <NavLink to={`/vendors/${v.slug}`}>
                        <TargetIcon slug={v.slug} />
                        <span>{v.title}</span>
                      </NavLink>
                    </SidebarMenuButton>
                    {v.busy && (
                      <SidebarMenuBadge>
                        <StatusIndicator tone="info">
                          <span className="sr-only">Running</span>
                        </StatusIndicator>
                      </SidebarMenuBadge>
                    )}
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        )}
      </SidebarContent>
      <SidebarRail />
    </Sidebar>
  )
}
