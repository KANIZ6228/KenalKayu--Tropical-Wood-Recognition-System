import { useRef } from 'react'

export function UploadPanel({ file, previewUrl, error, onFile, onRecognise, loading }) {
  const inputRef = useRef(null)

  function handleDrop(event) {
    event.preventDefault()
    onFile(event.dataTransfer.files[0])
  }

  return (
    <section className="panel upload-panel" aria-labelledby="upload-heading">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Image analysis</p>
          <h2 id="upload-heading">Upload a wood image</h2>
        </div>
        <span className="step-badge">01</span>
      </div>
      <div
        className="drop-zone"
        onClick={() => inputRef.current?.click()}
        onDragOver={(event) => event.preventDefault()}
        onDrop={handleDrop}
        role="button"
        tabIndex="0"
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') inputRef.current?.click()
        }}
        aria-label="Choose or drop an image"
      >
        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,image/jpeg,image/png"
          onChange={(event) => onFile(event.target.files[0])}
          hidden
        />
        {previewUrl ? (
          <img className="preview" src={previewUrl} alt={`Preview of ${file.name}`} />
        ) : (
          <>
            <span className="upload-icon" aria-hidden="true">↑</span>
            <strong>Drop an image here</strong>
            <span>or click to browse · JPG, PNG · up to 10 MB</span>
          </>
        )}
      </div>
      {file && <p className="file-name">{file.name}</p>}
      {error && <p className="inline-error" role="alert">{error}</p>}
      <button className="primary-button" type="button" onClick={onRecognise} disabled={!file || loading}>
        {loading ? <><span className="spinner" aria-hidden="true" /> Analysing…</> : 'Recognise image'}
      </button>
    </section>
  )
}
