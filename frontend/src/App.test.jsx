import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { vi } from 'vitest'
import App from './App'

const validResult = {
  status: 'ok',
  message: 'Prediction completed.',
  top_prediction: { species: 'durian', confidence: 0.91 },
  top3: [{ species: 'durian', confidence: 0.91 }, { species: 'gerutu', confidence: 0.05 }, { species: 'jelutong', confidence: 0.04 }],
  species_info: { display_name: 'TODO', botanical_name: 'TODO', description: 'TODO from approved source', sources: [{ title: 'TODO', url: 'TODO', attribution: 'TODO', approved_by: 'TODO' }] },
  model_version: 'test',
  confidence_threshold: 0.6,
  accepted: true,
}

function mockFetch(response) {
  global.fetch = vi.fn().mockResolvedValue({ ok: true, json: async () => response })
}

function upload() {
  const input = screen.getByLabelText('Choose or drop an image')
  const file = new File(['image'], 'wood.png', { type: 'image/png' })
  fireEvent.change(input.querySelector('input'), { target: { files: [file] } })
  return file
}

beforeEach(() => {
  mockFetch([])
  URL.createObjectURL = vi.fn(() => 'blob:test')
})

test('rejects invalid client upload type', () => {
  render(<App />)
  const input = screen.getByLabelText('Choose or drop an image').querySelector('input')
  fireEvent.change(input, { target: { files: [new File(['x'], 'note.txt', { type: 'text/plain' })] } })
  expect(screen.getByRole('alert')).toHaveTextContent('Unsupported file type')
})

test.each([
  ['ok', validResult, 'Recognition complete'],
  ['uncertain', { ...validResult, status: 'uncertain', message: 'Low confidence — this is the model’s best match, but the species is not confirmed.', accepted: false }, 'Best match — low confidence'],
  ['unsupported', { ...validResult, status: 'unsupported', message: 'Image is blurry', top_prediction: null, top3: [], species_info: null }, 'Image unsupported'],
])('renders %s result state', async (_state, response, heading) => {
  mockFetch(response)
  render(<App />)
  upload()
  fireEvent.click(screen.getByRole('button', { name: 'Recognise image' }))
  await waitFor(() => expect(screen.getByRole('heading', { name: heading })).toBeInTheDocument())
})

test('shows the best match and warning for a low-confidence prediction', async () => {
  mockFetch({
    ...validResult,
    status: 'uncertain',
    message: 'Low confidence — this is the model’s best match, but the species is not confirmed.',
    accepted: false,
  })
  render(<App />)
  upload()
  fireEvent.click(screen.getByRole('button', { name: 'Recognise image' }))
  expect(await screen.findByRole('heading', { name: 'Best match — low confidence' })).toBeInTheDocument()
  expect(screen.getByRole('heading', { name: 'durian' })).toBeInTheDocument()
  expect(screen.getByText(/best match/)).toBeInTheDocument()
  expect(screen.getByText(/acceptance threshold: 60%/)).toBeInTheDocument()
})

test('renders retryable network error', async () => {
  global.fetch = vi.fn().mockRejectedValue(new Error('offline'))
  render(<App />)
  upload()
  fireEvent.click(screen.getByRole('button', { name: 'Recognise image' }))
  expect(await screen.findByRole('alert')).toHaveTextContent('Unable to reach the API')
  expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
})

test('shows the server error message', async () => {
  global.fetch = vi.fn().mockResolvedValue({
    ok: false,
    status: 500,
    json: async () => ({ detail: 'Model artifacts are missing.' }),
  })
  render(<App />)
  upload()
  fireEvent.click(screen.getByRole('button', { name: 'Recognise image' }))
  expect(await screen.findByRole('alert')).toHaveTextContent('Model artifacts are missing.')
})
