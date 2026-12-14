import Link from "next/link";

import { AuthCallbackPanel } from "@/components/AuthCallbackPanel";

export default function AuthCallbackPage() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-[#F5F2EB] px-4 py-12 text-[#1F1E1B] dark:bg-[#121212] dark:text-[#EDEDED]">
      <div className="w-full max-w-md space-y-4">
        <div>
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-[#5E5A50] transition-colors hover:text-[#1F1E1B] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:text-[#898989] dark:hover:text-white dark:focus-visible:outline-[#3ECF8E]"
          >
            ← Back to home
          </Link>
        </div>
        <AuthCallbackPanel />
      </div>
    </div>
  );
}
