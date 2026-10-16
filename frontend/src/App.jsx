import { useEffect, useState } from 'react'
import { fetchSpecies, predictImage } from './api'
import { ResultCard } from './components/ResultCard'
import { SpeciesModal } from './components/SpeciesModal'
import { UploadPanel } from './components/UploadPanel'
import { validateUpload } from './validation'

export default function App() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [uploadError, setUploadError] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [networkError, setNetworkError] = useState('')
  const [species, setSpecies] = useState([])
  const [showSpecies, setShowSpecies] = useState(false)

  useEffect(() => {
    fetchSpecies().then(setSpecies).catch(() => setSpecies([]))
  }, [])

  function chooseFile(nextFile) {
    const error = validateUpload(nextFile)
    setUploadError(error || '')
    setResult(null)
    setNetworkError('')
    if (error) {
      setFile(null)
      setPreviewUrl('')
      return
    }
    setFile(nextFile)
    setPreviewUrl(URL.createObjectURL(nextFile))
  }

  async function recognise() {
    if (!file) return
    setLoading(true)
    setNetworkError('')
    setResult(null)
    try {
      setResult(await predictImage(file))
    } catch (error) {
      setNetworkError(error instanceof Error ? error.message : 'The recognition service returned an unknown error.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-shell">
      <header className="site-header">
        <a className="brand" href="/">KenalKayu<span>.</span></a>
        <button className="secondary-button" type="button" onClick={() => setShowSpecies(true)}>Supported species</button>
      </header>
      <main>
        <section className="hero">
          <div>
            <p className="eyebrow">Tropical wood recognition · research prototype</p>
            <h1>KenalKayu - Tropical Wood Recognition <em>Research Prototype</em></h1>
            <p className="hero-copy">A focused visual reference tool for recognising images from the collected CAIRO samples.</p>
          </div>
          <div className="hero-mark" aria-hidden="true">10<br /><span>species</span></div>
        </section>
        <section className="instructions" aria-labelledby="instructions-heading">
          <span className="info-icon" aria-hidden="true">i</span>
          <div><h2 id="instructions-heading">For the best result</h2><p>Use the same type of image used in training: evenly lit, in focus, and showing the wood clearly. Only the 10 supported species are recognised.</p></div>
        </section>
        <div className="workspace">
          <UploadPanel file={file} previewUrl={previewUrl} error={uploadError} onFile={chooseFile} onRecognise={recognise} loading={loading} />
          <div className="result-column">
            {networkError ? <div className="panel error-card" role="alert"><h2>Service unavailable</h2><p>{networkError}</p><button className="secondary-button" type="button" onClick={recognise}>Retry</button></div> : <ResultCard result={result} />}
            {!result && !networkError && <div className="empty-state"><span aria-hidden="true">✦</span><p>Your recognition result will appear here.</p></div>}
          </div>
        </div>
      </main>
      <footer>Research prototype · 10 species only · not a commercial wood identification service</footer>
      {showSpecies && <SpeciesModal species={species} onClose={() => setShowSpecies(false)} />}
    </div>
  )
}
