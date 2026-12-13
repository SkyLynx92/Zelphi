"use client";

import type { User } from "@supabase/supabase-js";
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

import { setOnAuthFailureHandler } from "@/lib/api";
import {
  getEmailConfirmRedirectUrl,
  getOAuthRedirectUrl,
  getSupabaseBrowserClient,
  isSupabaseConfigured,
} from "@/lib/supabase";

export type OAuthProvider = "github";

export interface AuthActionResult {
  error: string | null;
  requiresEmailConfirmation?: boolean;
}

export interface AuthContextValue {
  user: User | null;
  accessToken: string | null;
  loading: boolean;
  configured: boolean;
  sessionMessage?: string | null;
  clearSessionMessage?: () => void;
  signIn: (email: string, password: string) => Promise<AuthActionResult>;
  signUp: (email: string, password: string, displayName?: string) => Promise<AuthActionResult>;
  signInWithOAuth?: (provider: OAuthProvider) => Promise<AuthActionResult>;
  resendConfirmation?: (email: string) => Promise<AuthActionResult>;
  signOut: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const configured = isSupabaseConfigured();
  const [user, setUser] = useState<User | null>(null);
  const [accessToken, setAccessToken] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(configured);
  const [sessionMessage, setSessionMessage] = useState<string | null>(null);

  const clearSessionMessage = useCallback(() => {
    setSessionMessage(null);
  }, []);

  useEffect(() => {
    setOnAuthFailureHandler((message) => {
      setUser(null);
      setAccessToken(null);
      setSessionMessage(message);
    });
    return () => {
      setOnAuthFailureHandler(null);
    };
  }, []);

  useEffect(() => {
    if (!configured) {
      setLoading(false);
      return;
    }

    const client = getSupabaseBrowserClient();
    let mounted = true;

    void client.auth.getSession().then(({ data }) => {
      if (!mounted) return;
      setUser(data.session?.user ?? null);
      setAccessToken(data.session?.access_token ?? null);
      setLoading(false);
    });

    const {
      data: { subscription },
    } = client.auth.onAuthStateChange((event, session) => {
      if (event === "SIGNED_OUT") {
        setUser(null);
        setAccessToken(null);
        setLoading(false);
        return;
      }
      if (event === "TOKEN_REFRESHED" || event === "SIGNED_IN" || event === "INITIAL_SESSION") {
        setUser(session?.user ?? null);
        setAccessToken(session?.access_token ?? null);
        if (session?.access_token) {
          setSessionMessage(null);
        }
        setLoading(false);
        return;
      }
      setUser(session?.user ?? null);
      setAccessToken(session?.access_token ?? null);
      setLoading(false);
    });

    return () => {
      mounted = false;
      subscription.unsubscribe();
    };
  }, [configured]);

  const signIn = useCallback(
    async (email: string, password: string): Promise<AuthActionResult> => {
      if (!configured) {
        return { error: "Supabase authentication is not configured." };
      }
      const client = getSupabaseBrowserClient();
      const { data, error } = await client.auth.signInWithPassword({ email, password });
      if (error) {
        return { error: error.message };
      }
      setUser(data.session?.user ?? data.user ?? null);
      setAccessToken(data.session?.access_token ?? null);
      setSessionMessage(null);
      return { error: null };
    },
    [configured],
  );

  const signUp = useCallback(
    async (email: string, password: string, displayName?: string): Promise<AuthActionResult> => {
      if (!configured) {
        return { error: "Supabase authentication is not configured." };
      }
      const client = getSupabaseBrowserClient();
      const trimmedName = displayName?.trim();
      const emailRedirectTo = getEmailConfirmRedirectUrl();
      const { data, error } = await client.auth.signUp({
        email,
        password,
        options: trimmedName
          ? { emailRedirectTo, data: { display_name: trimmedName } }
          : { emailRedirectTo },
      });
      if (error) {
        return { error: error.message };
      }
      if (data.session) {
        setUser(data.session.user);
        setAccessToken(data.session.access_token);
        setSessionMessage(null);
        return { error: null, requiresEmailConfirmation: false };
      }
      return { error: null, requiresEmailConfirmation: true };
    },
    [configured],
  );

  const resendConfirmation = useCallback(
    async (email: string): Promise<AuthActionResult> => {
      if (!configured) {
        return { error: "Supabase authentication is not configured." };
      }
      const trimmedEmail = email.trim();
      if (!trimmedEmail) {
        return { error: "Please enter your email address." };
      }
      const client = getSupabaseBrowserClient();
      const { error } = await client.auth.resend({
        type: "signup",
        email: trimmedEmail,
        options: {
          emailRedirectTo: getEmailConfirmRedirectUrl(),
        },
      });
      if (error) {
        return { error: error.message };
      }
      return { error: null };
    },
    [configured],
  );

  const signInWithOAuth = useCallback(
    async (provider: OAuthProvider): Promise<AuthActionResult> => {
      if (!configured) {
        return { error: "Supabase authentication is not configured." };
      }
      const client = getSupabaseBrowserClient();
      const { error } = await client.auth.signInWithOAuth({
        provider,
        options: {
          redirectTo: getOAuthRedirectUrl(),
        },
      });
      if (error) {
        return { error: error.message };
      }
      return { error: null };
    },
    [configured],
  );

  const signOut = useCallback(async () => {
    if (!configured) {
      return;
    }
    const client = getSupabaseBrowserClient();
    await client.auth.signOut();
    setUser(null);
    setAccessToken(null);
    setSessionMessage(null);
  }, [configured]);

  return (
    <AuthContext.Provider
      value={{
        user,
        accessToken,
        loading,
        configured,
        sessionMessage,
        clearSessionMessage,
        signIn,
        signUp,
        signInWithOAuth,
        resendConfirmation,
        signOut,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider.");
  }
  return context;
}

export { AuthContext };
