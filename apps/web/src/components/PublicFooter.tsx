"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { type MouseEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { getPublicScrollBehavior } from "@/components/PublicHeader";

export function PublicFooter() {
  const pathname = usePathname();
  const { user, loading } = useAuth();
  const isAuthenticated = !loading && Boolean(user);

  function handleFeaturesClick(event: MouseEvent<HTMLAnchorElement>) {
    if (pathname !== "/") {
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
    <footer className="border-t border-[#E4DFD3] bg-[#EFECE4] dark:border-[#262626] dark:bg-[#171717]">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-6 text-xs text-[#5E5A50] dark:text-[#898989] lg:px-8">
        <div className="flex items-center gap-2.5">
          <span className="font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">Zelphi v1.2.0</span>
          <span>·</span>
          <span>Beyond Data. Into Intelligence.</span>
        </div>
        <div className="flex flex-wrap items-center gap-5">
          <Link
            href="/#features"
            onClick={handleFeaturesClick}
            className="hover:text-[#1F1E1B] dark:hover:text-white"
          >
            Features
          </Link>
          <Link href="/architecture" className="hover:text-[#1F1E1B] dark:hover:text-white">
            Architecture
          </Link>
          {isAuthenticated ? (
            <Link href="/overview" className="hover:text-[#1F1E1B] dark:hover:text-white">
              Open Workspace
            </Link>
          ) : (
            <Link href="/auth" className="hover:text-[#1F1E1B] dark:hover:text-white">
              Sign in
            </Link>
          )}
        </div>
      </div>
    </footer>
  );
}
