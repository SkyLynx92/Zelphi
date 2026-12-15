"use client";

import Link from "next/link";

import { useAuth } from "@/components/AuthProvider";

export function QuickStartAccountLink() {
  const { user } = useAuth();

  return (
    <Link
      href="/auth"
      className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3.5 py-2 text-xs font-medium text-[#1F1E1B] transition-colors hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:hover:bg-[#2A2A2A] dark:focus-visible:outline-[#3ECF8E]"
    >
      {user ? "Account" : "Sign in / Account"}
    </Link>
  );
}
