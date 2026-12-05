import { useEffect, useState } from 'react';

const base = (import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000/api/v1').replace(/\/+$/, '');

export function endpoint(path, params = {}) {
  const search = new URLSearchParams();
  for (const [name, value] of Object.entries(params)) {
    if (value != null && value !== '') search.set(name, value);
  }
  return search.size ? `${path}?${search}` : path;
}

async function get(path, signal) {
  let response;
  try {
    response = await fetch(`${base}${path}`, { signal });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error('Cannot reach the MarketSense API. Check that the backend is running.', { cause: error });
  }

  const body = await response.json().catch(() => null);
  // Health exposes dependency details even when the API responds with 503.
  if (path === '/health' && response.status === 503 && typeof body?.database_available === 'boolean') {
    return body;
  }
  if (!response.ok) {
    const message = typeof body?.detail === 'string' ? body.detail : `API request failed (HTTP ${response.status}).`;
    throw Object.assign(new Error(message), { status: response.status });
  }
  if (body === null) throw new Error('The MarketSense API returned an unreadable response.');
  return body;
}

export function useApi(path) {
  const [version, setVersion] = useState(0);
  const [result, setResult] = useState({ path, version, data: null, error: null });
  if (result.path !== path || result.version !== version) {
    setResult({ path, version, data: null, error: null });
  }

  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    get(path, controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setResult({ path, version, data, error: null });
      },
      (error) => {
        if (!controller.signal.aborted) setResult({ path, version, data: null, error });
      },
    );
    return () => controller.abort();
  }, [path, version]);

  return {
    data: result.data,
    error: result.error,
    loading: Boolean(path && !result.data && !result.error),
    retry: () => setVersion((previous) => previous + 1),
  };
}
