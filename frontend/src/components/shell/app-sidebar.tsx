"use client";

import {
  Activity,
  BarChart3,
  Cpu,
  FlaskConical,
  Gauge,
  Hourglass,
  LayoutDashboard,
  Radar,
  Settings,
  Wrench,
  type LucideIcon,
} from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";

import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
  useSidebar,
} from "@/components/ui/sidebar";
import { useDashboardSummary } from "@/lib/api/hooks";

interface NavItem {
  href: string;
  label: string;
  icon: LucideIcon;
}

const MONITORING: NavItem[] = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/machines", label: "Machines", icon: Cpu },
  { href: "/predictions", label: "Failure prediction", icon: Gauge },
  { href: "/rul", label: "Remaining useful life", icon: Hourglass },
  { href: "/anomalies", label: "Anomalies", icon: Radar },
];

const OPERATIONS: NavItem[] = [
  { href: "/maintenance", label: "Maintenance", icon: Wrench },
  { href: "/analytics", label: "Analytics", icon: BarChart3 },
  { href: "/mlops", label: "MLOps & models", icon: FlaskConical },
  { href: "/settings", label: "Settings", icon: Settings },
];

function isActive(pathname: string, href: string): boolean {
  return href === "/" ? pathname === "/" : pathname === href || pathname.startsWith(`${href}/`);
}

function NavGroup({ label, items, badges }: { label: string; items: NavItem[]; badges: Record<string, number | undefined> }) {
  const pathname = usePathname();
  const { setOpenMobile } = useSidebar();
  return (
    <SidebarGroup>
      <SidebarGroupLabel>{label}</SidebarGroupLabel>
      <SidebarGroupContent>
        <SidebarMenu>
          {items.map((item) => {
            const active = isActive(pathname, item.href);
            const badge = badges[item.href];
            return (
              <SidebarMenuItem key={item.href}>
                <SidebarMenuButton asChild isActive={active} tooltip={item.label}>
                  <Link href={item.href} aria-current={active ? "page" : undefined} onClick={() => setOpenMobile(false)}>
                    <item.icon aria-hidden />
                    <span>{item.label}</span>
                  </Link>
                </SidebarMenuButton>
                {badge ? (
                  <SidebarMenuBadge className="tabular" aria-label={`${badge} need attention`}>
                    {badge}
                  </SidebarMenuBadge>
                ) : null}
              </SidebarMenuItem>
            );
          })}
        </SidebarMenu>
      </SidebarGroupContent>
    </SidebarGroup>
  );
}

export function AppSidebar() {
  const summary = useDashboardSummary().data;
  const badges = {
    "/anomalies": summary?.active_anomalies || undefined,
    "/maintenance": summary?.tickets.pending || undefined,
  };
  return (
    <Sidebar collapsible="icon" variant="sidebar">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton size="lg" asChild>
              <Link href="/">
                <span className="flex aspect-square size-8 items-center justify-center rounded-md bg-primary text-primary-foreground">
                  <Activity aria-hidden className="size-4" />
                </span>
                <span className="grid flex-1 text-left leading-tight">
                  <span className="truncate text-sm font-semibold tracking-tight">PredMaint</span>
                  <span className="truncate text-xs text-muted-foreground">Machine health monitoring</span>
                </span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>
      <SidebarContent>
        <nav aria-label="Main" className="flex flex-col">
          <NavGroup label="Monitoring" items={MONITORING} badges={badges} />
          <NavGroup label="Operations" items={OPERATIONS} badges={badges} />
        </nav>
      </SidebarContent>
      <SidebarFooter>
        <p className="px-2 pb-1 text-[11px] leading-relaxed text-muted-foreground group-data-[collapsible=icon]:hidden">
          Models are trained on synthetic (AI4I) and simulated (C-MAPSS) data. Predictions are model outputs, not measurements.
        </p>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  );
}
