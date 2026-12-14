import type { User } from "@supabase/supabase-js";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import AuthPage from "@/app/auth/page";
import SettingsPage from "@/app/settings/page";
import { AuthContext, AuthProvider } from "@/components/AuthProvider";
import { ThemeProvider } from "@/components/ThemeProvider";
import { getApiBaseUrl } from "@/lib/api";
import {
  DARK_MEDIA_QUERY,
  LEGACY_THEME_STORAGE_KEY,
  THEME_INIT_SCRIPT,
  THEME_STORAGE_KEY,
  getChartTheme,
  readStoredTheme,
} from "@/lib/theme";

vi.mock("next/navigation", () => ({
  usePathname: () => "/settings",
  useRouter: () => ({ push: vi.fn() }),
}));

interface MockMatchMediaController {
  setMatches: (matches: boolean) => void;
}

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.has(key) ? (store.get(key) ?? null) : null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(key);
    },
    setItem(key: string, value: string) {
      store.set(key, String(value));
    },
  };
}

function installLocalStorageMock(): Storage {
  const memoryStorage = createMemoryStorage();
  Object.defineProperty(window, "localStorage", {
    writable: true,
    configurable: true,
    value: memoryStorage,
  });
  Object.defineProperty(globalThis, "localStorage", {
    writable: true,
    configurable: true,
    value: memoryStorage,
  });
  return memoryStorage;
}

function installMatchMediaMock(initialDark: boolean): MockMatchMediaController {
  let matches = initialDark;
  const listeners = new Set<(event: MediaQueryListEvent) => void>();

  const mockMatchMedia = vi.fn().mockImplementation((query: string) => ({
    get matches() {
      return query === DARK_MEDIA_QUERY ? matches : false;
    },
    media: query,
    onchange: null,
    addEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
      listeners.add(listener);
    },
    removeEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
      listeners.delete(listener);
    },
    addListener: (listener: (event: MediaQueryListEvent) => void) => {
      listeners.add(listener);
    },
    removeListener: (listener: (event: MediaQueryListEvent) => void) => {
      listeners.delete(listener);
    },
    dispatchEvent: vi.fn(),
  }));

  Object.defineProperty(window, "matchMedia", {
    writable: true,
    configurable: true,
    value: mockMatchMedia,
  });

  return {
    setMatches(nextDark: boolean) {
      matches = nextDark;
      const event = {
        matches: nextDark,
        media: DARK_MEDIA_QUERY,
      } as MediaQueryListEvent;
      for (const listener of listeners) {
        listener(event);
      }
    },
  };
}

function renderSettings() {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <SettingsPage />
      </AuthProvider>
    </ThemeProvider>,
  );
}

describe("Zelphi Theme System (Light / Dark / System)", () => {
  beforeEach(() => {
    installLocalStorageMock();
    document.documentElement.classList.remove("dark");
    document.documentElement.style.colorScheme = "";
    delete document.documentElement.dataset.theme;
  });

  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage?.clear();
    document.documentElement.classList.remove("dark");
    document.documentElement.style.colorScheme = "";
    delete document.documentElement.dataset.theme;
  });

  it("defaults to System on first visit and follows light OS preference", () => {
    installMatchMediaMock(false);
    renderSettings();

    expect(screen.getByRole("radio", { name: "System" })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByRole("radio", { name: "Light" })).toHaveAttribute("aria-checked", "false");
    expect(screen.getByRole("radio", { name: "Dark" })).toHaveAttribute("aria-checked", "false");
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(document.documentElement.style.colorScheme).toBe("light");
    expect(screen.getByText(/Active appearance: Light\./i)).toBeInTheDocument();
  });

  it("defaults to System on first visit and follows dark OS preference", () => {
    installMatchMediaMock(true);
    renderSettings();

    expect(screen.getByRole("radio", { name: "System" })).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(document.documentElement.style.colorScheme).toBe("dark");
    expect(screen.getByText(/Active appearance: Dark\./i)).toBeInTheDocument();
  });

  it("switches between Light, Dark, and System and supports keyboard navigation", () => {
    installMatchMediaMock(false);
    renderSettings();

    const lightRadio = screen.getByRole("radio", { name: "Light" });
    const darkRadio = screen.getByRole("radio", { name: "Dark" });
    const systemRadio = screen.getByRole("radio", { name: "System" });

    fireEvent.click(darkRadio);
    expect(darkRadio).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");

    fireEvent.click(lightRadio);
    expect(lightRadio).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");

    // Keyboard navigation: Light -> ArrowRight -> Dark -> ArrowRight -> System -> Home -> Light
    fireEvent.keyDown(lightRadio, { key: "ArrowRight" });
    expect(darkRadio).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    fireEvent.keyDown(darkRadio, { key: "ArrowRight" });
    expect(systemRadio).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(false);

    fireEvent.keyDown(systemRadio, { key: "Home" });
    expect(lightRadio).toHaveAttribute("aria-checked", "true");
  });

  it("persists explicit Light and Dark selections across sessions overriding OS preference", () => {
    installMatchMediaMock(false);
    const firstRender = renderSettings();

    fireEvent.click(screen.getByRole("radio", { name: "Dark" }));
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    firstRender.unmount();

    // Simulate a fresh page reload where OS still prefers light
    document.documentElement.classList.remove("dark");
    const secondRender = renderSettings();
    expect(screen.getByRole("radio", { name: "Dark" })).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    // Switch explicitly to Light, remount under dark OS preference
    fireEvent.click(screen.getByRole("radio", { name: "Light" }));
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
    secondRender.unmount();

    installMatchMediaMock(true);
    renderSettings();
    expect(screen.getByRole("radio", { name: "Light" })).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(false);
  });

  it("reacts dynamically to OS color-scheme changes only when System is selected", () => {
    const media = installMatchMediaMock(false);
    renderSettings();

    expect(document.documentElement.classList.contains("dark")).toBe(false);

    act(() => {
      media.setMatches(true);
    });
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(screen.getByText(/Active appearance: Dark\./i)).toBeInTheDocument();

    // Explicit Light selection ignores subsequent OS changes
    fireEvent.click(screen.getByRole("radio", { name: "Light" }));
    expect(document.documentElement.classList.contains("dark")).toBe(false);

    act(() => {
      media.setMatches(false);
      media.setMatches(true);
    });
    expect(document.documentElement.classList.contains("dark")).toBe(false);

    // Returning to System immediately picks up dark OS preference again
    fireEvent.click(screen.getByRole("radio", { name: "System" }));
    expect(document.documentElement.classList.contains("dark")).toBe(true);
  });

  it("maintains the selected theme across page navigation including authentication pages", () => {
    installMatchMediaMock(false);

    function MiniRouterHarness() {
      const [route, setRoute] = useState<"settings" | "auth">("settings");
      return (
        <ThemeProvider>
          <AuthProvider>
            <button type="button" onClick={() => setRoute("auth")}>
              Navigate to Auth
            </button>
            <button type="button" onClick={() => setRoute("settings")}>
              Navigate to Settings
            </button>
            {route === "settings" ? <SettingsPage /> : <AuthPage />}
          </AuthProvider>
        </ThemeProvider>
      );
    }

    render(<MiniRouterHarness />);

    fireEvent.click(screen.getByRole("radio", { name: "Dark" }));
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Navigate to Auth" }));
    expect(screen.getByRole("heading", { name: /Sign in to Zelphi/i })).toBeInTheDocument();
    expect(screen.getAllByRole("img", { name: "Zelphi logo" }).length).toBeGreaterThanOrEqual(1);
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(document.documentElement.style.colorScheme).toBe("dark");

    fireEvent.click(screen.getByRole("button", { name: "Navigate to Settings" }));
    expect(screen.getByRole("radio", { name: "Dark" })).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
  });

  it("applies the resolved theme before hydration via THEME_INIT_SCRIPT without flash", () => {
    // 1. First visit + dark OS preference -> dark applied immediately
    installMatchMediaMock(true);
    window.localStorage.clear();
    new Function(THEME_INIT_SCRIPT)();
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(document.documentElement.style.colorScheme).toBe("dark");

    // 2. Stored explicit light + dark OS preference -> light applied immediately
    window.localStorage.setItem(THEME_STORAGE_KEY, "light");
    new Function(THEME_INIT_SCRIPT)();
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(document.documentElement.style.colorScheme).toBe("light");

    // 3. Stored explicit dark + light OS preference -> dark applied immediately
    installMatchMediaMock(false);
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");
    new Function(THEME_INIT_SCRIPT)();
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(document.documentElement.style.colorScheme).toBe("dark");

    // 4. Invalid stored value falls back cleanly to system preference
    window.localStorage.setItem(THEME_STORAGE_KEY, "invalid-value");
    new Function(THEME_INIT_SCRIPT)();
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(document.documentElement.style.colorScheme).toBe("light");

    // 5. Legacy dataforge-theme key is migrated once to zelphi-theme before paint
    window.localStorage.clear();
    window.localStorage.setItem(LEGACY_THEME_STORAGE_KEY, "dark");
    new Function(THEME_INIT_SCRIPT)();
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    expect(window.localStorage.getItem(LEGACY_THEME_STORAGE_KEY)).toBeNull();
  });

  it("migrates legacy dataforge-theme preference via readStoredTheme", () => {
    window.localStorage.setItem(LEGACY_THEME_STORAGE_KEY, "dark");
    expect(readStoredTheme()).toBe("dark");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    expect(window.localStorage.getItem(LEGACY_THEME_STORAGE_KEY)).toBeNull();
  });

  it("provides distinct light and dark chart palettes", () => {
    const light = getChartTheme("light");
    const dark = getChartTheme("dark");

    expect(light.tooltipBackground).not.toBe(dark.tooltipBackground);
    expect(light.grid).not.toBe(dark.grid);
    expect(light.tick).not.toBe(dark.tick);
    expect(light.secondarySeries).not.toBe(dark.secondarySeries);
  });

  it("syncs theme across browser tabs via storage events and handles restricted storage gracefully", () => {
    installMatchMediaMock(false);
    renderSettings();

    act(() => {
      window.dispatchEvent(
        new StorageEvent("storage", {
          key: THEME_STORAGE_KEY,
          newValue: "dark",
        }),
      );
    });
    expect(screen.getByRole("radio", { name: "Dark" })).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    // Restricted localStorage (throws SecurityError) should never crash theme switching
    Object.defineProperty(window, "localStorage", {
      writable: true,
      configurable: true,
      value: {
        getItem: () => {
          throw new Error("SecurityError");
        },
        setItem: () => {
          throw new Error("SecurityError");
        },
        clear: () => {},
      },
    });

    expect(() => {
      fireEvent.click(screen.getByRole("radio", { name: "Light" }));
    }).not.toThrow();
    expect(document.documentElement.classList.contains("dark")).toBe(false);
  });

  it("displays Authentication card without Configured API Base URL card on Settings", () => {
    installMatchMediaMock(false);
    const signOut = vi.fn().mockResolvedValue(undefined);
    const mockUser = {
      id: "11111111-1111-1111-1111-111111111111",
      email: "alice@example.com",
    } as User;

    render(
      <ThemeProvider>
        <AuthContext.Provider
          value={{
            user: mockUser,
            accessToken: "jwt-alice",
            loading: false,
            configured: true,
            signIn: vi.fn().mockResolvedValue({ error: null }),
            signUp: vi.fn().mockResolvedValue({ error: null }),
            signOut,
          }}
        >
          <SettingsPage />
        </AuthContext.Provider>
      </ThemeProvider>,
    );

    expect(screen.queryByText(/Configured API Base URL/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/http:\/\/localhost:8000/i)).not.toBeInTheDocument();
    expect(screen.queryByText(getApiBaseUrl())).not.toBeInTheDocument();

    const accountSection = screen.getByRole("region", { name: "Account & Connection" });
    expect(within(accountSection).getByText("Authentication")).toBeInTheDocument();
    expect(within(accountSection).getByText("alice@example.com")).toBeInTheDocument();

    const signOutButton = within(accountSection).getByRole("button", { name: "Sign out" });
    expect(signOutButton).toBeVisible();
    fireEvent.click(signOutButton);
    expect(signOut).toHaveBeenCalledTimes(1);
  });
});
