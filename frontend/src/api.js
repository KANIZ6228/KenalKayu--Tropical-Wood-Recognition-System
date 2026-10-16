const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options)
  } catch {
    throw new Error(`Unable to reach the API at ${API_BASE_URL}. Make sure the backend is running.`)
  }
  if (!response.ok) {
    let message = `Server request failed (${response.status})`
    try {
      const errorBody = await response.json()
      if (typeof errorBody.detail === 'string') message = errorBody.detail
      else if (typeof errorBody.message === 'string') message = errorBody.message
    } catch {
      // Keep the HTTP status when the server did not return JSON.
    }
    throw new Error(message)
  }
  return response.json()
}

export function predictImage(file) {
  const formData = new FormData()
  formData.append('file', file)
  return request('/predict', { method: 'POST', body: formData })
}

export function fetchSpecies() {
  return request('/species')
}
