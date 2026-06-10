const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body}`);
  }
  return response.json();
}

export const api = {
  health: () => request('/health'),
  metrics: () => request('/metrics'),
  alerts: () => request('/alerts?limit=20'),
  alert: (txnId) => request(`/alerts/${encodeURIComponent(txnId)}`),
  explain: (txnId) => request(`/explain/${encodeURIComponent(txnId)}`),
  predict: (payload) => request('/predict', { method: 'POST', body: JSON.stringify(payload) }),
};
