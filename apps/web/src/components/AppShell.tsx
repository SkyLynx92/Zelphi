"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { useAuth } from "@/components/AuthProvider";

type NavKey =
  | "overview"
  | "projects"
  | "datasets"
  | "experiments"
  | "playground"
  | "reports"
  | "settings";

interface NavItem {
  key: NavKey;
  label: string;
  href: string;
}

const WORKSPACE_NAV_ITEMS: NavItem[] = [
  { key: "overview", label: "Overview", href: "/overview" },
  { key: "projects", label: "Projects", href: "/projects" },
  { key: "datasets", label: "Datasets", href: "/datasets" },
];

const MODELING_NAV_ITEMS: NavItem[] = [
  { key: "experiments", label: "Experiments", href: "/experiments" },
  { key: "playground", label: "Playground", href: "/playground" },
  { key: "reports", label: "Reports", href: "/reports" },
];

const SETTINGS_NAV_ITEM: NavItem = { key: "settings", label: "Settings", href: "/settings" };

function NavIcon({ itemKey, active }: { itemKey: NavKey; active: boolean }) {
  const colorClass = active
    ? "text-[#006239] dark:text-[#3ECF8E]"
    : "text-[#5E5A50] group-hover:text-[#1F1E1B] dark:text-[#898989] dark:group-hover:text-[#EDEDED]";
  const commonProps = {
    "aria-hidden": true as const,
    viewBox: "0 0 20 20",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.75,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    className: `h-4 w-4 shrink-0 transition-colors ${colorClass}`,
  };

  switch (itemKey) {
    case "overview":
      return (
        <svg {...commonProps}>
          <rect x="3" y="3" width="6" height="6" rx="1.25" />
          <rect x="11" y="3" width="6" height="6" rx="1.25" />
          <rect x="3" y="11" width="6" height="6" rx="1.25" />
          <rect x="11" y="11" width="6" height="6" rx="1.25" />
        </svg>
      );
    case "projects":
      return (
        <svg {...commonProps}>
          <path d="M2.75 5.5A1.75 1.75 0 0 1 4.5 3.75h3.1l1.5 1.75h6.4a1.75 1.75 0 0 1 1.75 1.75v7.5a1.75 1.75 0 0 1-1.75 1.75H4.5a1.75 1.75 0 0 1-1.75-1.75V5.5Z" />
        </svg>
      );
    case "datasets":
      return (
        <svg {...commonProps}>
          <ellipse cx="10" cy="5.25" rx="6.25" ry="2.25" />
          <path d="M3.75 5.25v9.5C3.75 16 6.55 17 10 17s6.25-1 6.25-2.25v-9.5" />
          <path d="M3.75 10C3.75 11.24 6.55 12.25 10 12.25s6.25-1 6.25-2.25" />
        </svg>
      );
    case "experiments":
      return (
        <svg {...commonProps}>
          <path d="M7.5 3.25h5M8.5 3.25v4.3l-4.2 6.8a1.25 1.25 0 0 0 1.07 1.9h9.26a1.25 1.25 0 0 0 1.07-1.9l-4.2-6.8v-4.3" />
          <path d="M6.3 12h7.4" />
        </svg>
      );
    case "playground":
      return (
        <svg {...commonProps}>
          <polygon points="6.25 4.25 16 10 6.25 15.75 6.25 4.25" />
        </svg>
      );
    case "reports":
      return (
        <svg {...commonProps}>
          <path d="M5.5 2.75h6.25L15.75 6.75v10a1.5 1.5 0 0 1-1.5 1.5h-8.75a1.5 1.5 0 0 1-1.5-1.5v-12.5a1.5 1.5 0 0 1 1.5-1.5Z" />
          <path d="M11.75 2.75v4h4M7.25 10.5h5.5M7.25 13.75h4" />
        </svg>
      );
    case "settings":
      return (
        <svg {...commonProps}>
          <circle cx="10" cy="10" r="2.75" />
          <path d="M10 2.75v1.5M10 15.75v1.5M2.75 10h1.5M15.75 10h1.5M4.88 4.88l1.06 1.06M14.06 14.06l1.06 1.06M15.12 4.88l-1.06 1.06M5.94 14.06l-1.06 1.06" />
        </svg>
      );
  }
}

function SidebarNavItem({
  item,
  pathname,
}: {
  item: NavItem;
  pathname: string | null;
}) {
  const isActive = Boolean(pathname?.startsWith(item.href));

  return (
    <li>
      <Link
        href={item.href}
        aria-current={isActive ? "page" : undefined}
        className={`group relative flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E] ${
          isActive
            ? "bg-[#E6F4EC] text-[#006239] dark:bg-[#222222] dark:text-white"
            : "text-[#5E5A50] hover:bg-[#E4DFD3]/60 hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:bg-[#1E1E1E] dark:hover:text-[#EDEDED]"
        }`}
      >
        {isActive ? (
          <span
            aria-hidden="true"
            className="absolute bottom-1.5 left-0 top-1.5 w-[3px] rounded-r-full bg-[#006239] dark:bg-[#3ECF8E]"
          />
        ) : null}
        <NavIcon itemKey={item.key} active={isActive} />
        <span className="truncate">{item.label}</span>
      </Link>
    </li>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const { user, loading, signOut } = useAuth();

  return (
    <div className="min-h-screen bg-[#F5F2EB] text-[#1F1E1B] dark:bg-[#121212] dark:text-[#EDEDED]">
      <div className="mx-auto flex min-h-screen max-w-7xl flex-col lg:flex-row">
        <aside className="flex flex-col justify-between border-b border-[#E4DFD3] bg-[#EFECE4] dark:border-[#262626] dark:bg-[#171717] lg:w-64 lg:shrink-0 lg:border-b-0 lg:border-r">
          <div>
            <div className="flex items-center justify-between gap-2 border-b border-[#E4DFD3] px-4 py-4 dark:border-[#262626]">
              <Link
                href="/overview"
                className="flex min-w-0 items-center gap-3 rounded-lg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E]"
              >
                <img
                  src="/brand/zelphi-logo.png"
                  alt="Zelphi logo"
                  width={40}
                  height={40}
                  className="h-10 w-10 shrink-0 rounded-lg bg-black object-contain"
                />
                <div className="min-w-0">
                  <span className="block truncate text-base font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
                    Zelphi
                  </span>
                  <p className="truncate text-[11px] leading-tight text-[#5E5A50] dark:text-[#898989]">
                    Beyond Data. Into Intelligence.
                  </p>
                </div>
              </Link>
              <span className="shrink-0 rounded-md bg-[#F0ECE3] px-2 py-0.5 text-xs font-medium text-[#5E5A50] dark:bg-[#222222] dark:text-[#A1A1A1]">
                v1.2.0
              </span>
            </div>

            <nav aria-label="Main navigation" className="space-y-4 p-3">
              <div>
                <p className="mb-1.5 px-3 text-[10px] font-semibold uppercase tracking-wider text-[#5E5A50]/80 dark:text-[#737373]">
                  Workspace
                </p>
                <ul className="grid grid-cols-2 gap-1 sm:grid-cols-3 lg:grid-cols-1">
                  {WORKSPACE_NAV_ITEMS.map((item) => (
                    <SidebarNavItem key={item.key} item={item} pathname={pathname} />
                  ))}
                </ul>
              </div>

              <div>
                <p className="mb-1.5 px-3 text-[10px] font-semibold uppercase tracking-wider text-[#5E5A50]/80 dark:text-[#737373]">
                  Modeling
                </p>
                <ul className="grid grid-cols-2 gap-1 sm:grid-cols-3 lg:grid-cols-1">
                  {MODELING_NAV_ITEMS.map((item) => (
                    <SidebarNavItem key={item.key} item={item} pathname={pathname} />
                  ))}
                </ul>
              </div>

              <div className="border-t border-[#E4DFD3] pt-3 dark:border-[#262626]">
                <ul className="grid grid-cols-2 gap-1 sm:grid-cols-3 lg:grid-cols-1">
                  <SidebarNavItem item={SETTINGS_NAV_ITEM} pathname={pathname} />
                </ul>
              </div>
            </nav>
          </div>

          <div className="border-t border-[#E4DFD3] px-4 py-3 text-sm dark:border-[#262626]">
            {loading ? (
              <p className="text-xs text-[#5E5A50] dark:text-[#898989]">Checking session…</p>
            ) : user ? (
              <div className="space-y-2">
                <div>
                  <p className="text-xs text-[#5E5A50] dark:text-[#898989]">Signed in as</p>
                  <p className="truncate font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                    {user.email ?? user.id}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => void signOut()}
                  className="w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#1F1E1B] transition-colors hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:hover:bg-[#2A2A2A] dark:focus-visible:outline-[#3ECF8E]"
                >
                  Sign out
                </button>
              </div>
            ) : (
              <Link
                href="/auth"
                className="block rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-2 text-center text-xs font-medium text-white hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
              >
                Sign in / Sign up
              </Link>
            )}
          </div>
        </aside>

        <main className="min-w-0 flex-1 px-6 py-8 lg:px-10">{children}</main>
      </div>
    </div>
  );
}
