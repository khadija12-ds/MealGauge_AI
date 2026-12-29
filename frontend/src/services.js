const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options
  })
  const body = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`)
  return body
}
export const getHealth = () => request('/health')
export const getDashboard = () => request('/dashboard')
export const predictWaste = (features) => request('/predict', { method: 'POST', body: JSON.stringify({ features }) })
export const askAssistant = (question) => request('/ask', { method: 'POST', body: JSON.stringify({ question }) })
