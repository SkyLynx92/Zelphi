"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { type MouseEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { ThemeSegmentedControl } from "@/components/ThemeSegmentedControl";

export function getPublicScrollBehavior(): ScrollBehavior {
  if (
    typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches
  ) {
    return "auto";
  }
  return "smooth";
}

export function PublicHeader() {
  const pathname = usePathname();
  const { user, loading } = useAuth();
  const isAuthenticated = !loading && Boolean(user);
  const isHomePage = pathname === "/";

  function handleBrandClick(event: MouseEvent<HTMLAnchorElement>) {
    if (!isHomePage) {
      return;
    }
    event.preventDefault();
    window.scrollTo({ top: 0, behavior: getPublicScrollBehavior() });
    window.history.replaceState(null, "", "/");
  }

  function handleFeaturesClick(event: MouseEvent<HTMLAnchorElement>) {
    if (!isHomePage) {
      return;
    }
    const target = document.getElementById("features");
    if (!target) {
      return;
    }
    event.preventDefault();
    target.scrollIntoView({ behavior: getPublicScrollBehavior(), block: "start" });
    window.history.replaceState(null, "", "#features");
  }

  return (
    <header className="sticky top-0 z-30 border-b border-[#E4DFD3] bg-[#F5F2EB]/90 backdrop-blur dark:border-[#262626] dark:bg-[#121212]/90">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-6 py-3.5 lg:px-8">
        <div className="flex items-center gap-3">
          <Link
            href="/"
            onClick={handleBrandClick}
            className="flex items-center gap-2.5 rounded-lg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E]"
          >
            <img
              src="/brand/zelphi-logo.png"
              alt="Zelphi logo"
              width={32}
              height={32}
              className="h-8 w-8 shrink-0 rounded-lg bg-black object-contain"
            />
            <span className="text-base font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
              Zelphi
            </span>
          </Link>
          <span className="rounded-md bg-[#F0ECE3] px-2 py-0.5 text-xs font-medium text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
            v1.3.0
          </span>
        </div>

        <nav
          aria-label="Public navigation"
          className="hidden items-center gap-6 text-sm font-medium text-[#5E5A50] dark:text-[#898989] md:flex"
        >
          <Link
            href="/#features"
            onClick={handleFeaturesClick}
            className="transition-colors hover:text-[#1F1E1B] dark:hover:text-white"
          >
            Features
          </Link>
          <Link
            href="/architecture"
            className={`transition-colors hover:text-[#1F1E1B] dark:hover:text-white ${
              pathname === "/architecture"
                ? "text-[#006239] dark:text-[#3ECF8E]"
                : ""
            }`}
          >
            Architecture
          </Link>
        </nav>

        <div className="flex items-center gap-2.5">
          <ThemeSegmentedControl compact />
          {isAuthenticated ? (
            <Link
              href="/overview"
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
            >
              Open Workspace
            </Link>
          ) : (
            <>
              <Link
                href="/auth"
                className="hidden rounded-lg px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] hover:text-[#1F1E1B] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:text-[#898989] dark:hover:bg-[#1F1F1F] dark:hover:text-white dark:focus-visible:outline-[#3ECF8E] sm:inline-block"
              >
                Sign in
              </Link>
              <Link
                href="/auth"
                className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
              >
                Get Started
              </Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
