"use client";

import { useRef, type KeyboardEvent } from "react";

import { useTheme } from "@/components/ThemeProvider";
import { THEME_OPTIONS, type ThemePreference } from "@/lib/theme";

function ThemeIcon({ option }: { option: ThemePreference }) {
  if (option === "light") {
    return (
      <svg
        aria-hidden="true"
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.75}
        strokeLinecap="round"
        strokeLinejoin="round"
        className="h-4 w-4 shrink-0"
      >
        <circle cx="10" cy="10" r="3.5" />
        <path d="M10 2.5v1.75M10 15.75v1.75M2.5 10h1.75M15.75 10h1.75M4.7 4.7l1.25 1.25M14.05 14.05l1.25 1.25M15.3 4.7l-1.25 1.25M5.95 14.05L4.7 15.3" />
      </svg>
    );
  }

  if (option === "dark") {
    return (
      <svg
        aria-hidden="true"
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.75}
        strokeLinecap="round"
        strokeLinejoin="round"
        className="h-4 w-4 shrink-0"
      >
        <path d="M16.5 11.75A6.5 6.5 0 0 1 8.25 3.5a6.5 6.5 0 1 0 8.25 8.25Z" />
      </svg>
    );
  }

  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      className="h-4 w-4 shrink-0"
    >
      <rect x="2.75" y="3.5" width="14.5" height="10" rx="1.75" />
      <path d="M7.5 16.5h5M10 13.5v3" />
    </svg>
  );
}

export function ThemeSegmentedControl({
  labelledBy,
  compact = false,
}: {
  labelledBy?: string;
  compact?: boolean;
}) {
  const { theme, resolvedTheme, setTheme } = useTheme();
  const buttonRefs = useRef<Array<HTMLButtonElement | null>>([]);

  function selectByIndex(index: number) {
    const normalized = (index + THEME_OPTIONS.length) % THEME_OPTIONS.length;
    const option = THEME_OPTIONS[normalized];
    if (!option) return;
    setTheme(option.value);
    buttonRefs.current[normalized]?.focus();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>, currentIndex: number) {
    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      event.preventDefault();
      selectByIndex(currentIndex + 1);
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      event.preventDefault();
      selectByIndex(currentIndex - 1);
    } else if (event.key === "Home") {
      event.preventDefault();
      selectByIndex(0);
    } else if (event.key === "End") {
      event.preventDefault();
      selectByIndex(THEME_OPTIONS.length - 1);
    }
  }

  const activeOption =
    THEME_OPTIONS.find((option) => option.value === theme) ?? THEME_OPTIONS[2];

  const radioGroup = (
    <div
      role="radiogroup"
      aria-label={labelledBy ? undefined : "Theme preference"}
      aria-labelledby={labelledBy}
      className={
        compact
          ? "inline-grid grid-cols-3 gap-0.5 rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-0.5 dark:border-[#2A2A2A] dark:bg-[#232323]"
          : "inline-grid w-full max-w-md grid-cols-3 gap-1 rounded-xl border border-[#E4DFD3] bg-[#F0ECE3] p-1 dark:border-[#2A2A2A] dark:bg-[#232323]"
      }
    >
      {THEME_OPTIONS.map((option, index) => {
        const isSelected = theme === option.value;
        return (
          <button
            key={option.value}
            ref={(el) => {
              buttonRefs.current[index] = el;
            }}
            type="button"
            role="radio"
            aria-label={option.label}
            aria-checked={isSelected}
            tabIndex={isSelected ? 0 : -1}
            onClick={() => setTheme(option.value)}
            onKeyDown={(event) => handleKeyDown(event, index)}
            className={`flex items-center justify-center font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E] ${
              compact
                ? "gap-1.5 rounded-md px-2.5 py-1 text-xs"
                : "gap-2 rounded-lg px-3 py-2 text-sm"
            } ${
              isSelected
                ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
            }`}
          >
            <ThemeIcon option={option.value} />
            <span className={compact ? "hidden sm:inline" : undefined}>{option.label}</span>
          </button>
        );
      })}
    </div>
  );

  if (compact) {
    return radioGroup;
  }

  return (
    <div className="space-y-3">
      {radioGroup}

      <p className="text-xs text-[#5E5A50] dark:text-[#898989]" aria-live="polite">
        {activeOption.description}{" "}
        {theme === "system" ? (
          <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
            Active appearance: {resolvedTheme === "dark" ? "Dark" : "Light"}.
          </span>
        ) : null}
      </p>
    </div>
  );
}
