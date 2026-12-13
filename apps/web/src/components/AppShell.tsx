"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { useAuth } from "@/components/AuthProvider";

interface NavItem {
  label: string;
  href: string;
}

const NAV_ITEMS: NavItem[] = [
  { label: "Overview", href: "/" },
  { label: "Projects", href: "/projects" },
  { label: "Datasets", href: "/datasets" },
  { label: "Experiments", href: "/experiments" },
  { label: "Playground", href: "/playground" },
  { label: "Reports", href: "/reports" },
  { label: "Settings", href: "/settings" },
];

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
                href="/"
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
              <span className="shrink-0 rounded-md bg-[#F0ECE3] px-2 py-0.5 text-xs font-medium text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                v1.1.0
              </span>
            </div>

            <nav aria-label="Main navigation" className="p-3">
              <ul className="grid grid-cols-2 gap-1 sm:grid-cols-3 lg:grid-cols-1">
                {NAV_ITEMS.map((item) => {
                  const isActive =
                    item.href === "/" ? pathname === "/" : pathname?.startsWith(item.href);
                  return (
                    <li key={item.label}>
                      <Link
                        href={item.href}
                        aria-current={isActive ? "page" : undefined}
                        className={`flex items-center justify-between rounded-lg px-3 py-2 text-sm font-medium focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E] ${
                          isActive
                            ? "bg-[#E6F4EC] text-[#006239] dark:bg-[#262626] dark:text-white"
                            : "text-[#5E5A50] hover:bg-[#E4DFD3]/60 hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:bg-[#1F1F1F] dark:hover:text-white"
                        }`}
                      >
                        <span>{item.label}</span>
                      </Link>
                    </li>
                  );
                })}
              </ul>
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
                  className="w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C] dark:focus-visible:outline-[#3ECF8E]"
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
