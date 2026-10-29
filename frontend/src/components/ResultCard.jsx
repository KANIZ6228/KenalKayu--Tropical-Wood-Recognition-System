export function ResultCard({ result }) {
  if (!result) return null
  const isSuccess = result.status === 'ok'
  const isUncertain = result.status === 'uncertain'
  const isUnsupported = result.status === 'unsupported'
  const isOutOfDomain = result.status === 'out_of_domain'
  return (
    <section className={`panel result-card ${result.status}`} aria-live="polite" aria-labelledby="result-heading">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Analysis result</p>
          <h2 id="result-heading">
            {isSuccess ? 'Recognition complete' : 
             isUncertain ? 'Best match — low confidence' : 
             isOutOfDomain ? 'Not a recognized wood species' : 
             'Image unsupported'}
          </h2>
        </div>
        <span className="status-pill">
          {isUncertain ? 'low confidence' : 
           isOutOfDomain ? 'not in dataset' : 
           result.status}
        </span>
      </div>
      <p className="result-message">{result.message}</p>
      {result.top_prediction && (
        <div className="top-result">
          <div>
            <span className="muted-label">{isOutOfDomain ? 'Closest match (not recognized)' : 'Top prediction'}</span>
            <h3>{result.top_prediction.species}</h3>
          </div>
          <strong>{Math.round(result.top_prediction.confidence * 100)}%</strong>
        </div>
      )}
      {result.model_version && (
        <p className="diagnostic-details">
          Model: {result.model_version}
          {typeof result.confidence_threshold === 'number' && ` · acceptance threshold: ${Math.round(result.confidence_threshold * 100)}%`}
          {!isUnsupported && !isOutOfDomain && ` · ${result.accepted ? 'accepted' : 'flagged for review'}`}
        </p>
      )}
      {result.top_prediction && !isOutOfDomain && (
        <div className="confidence-track" aria-label={`Confidence ${Math.round(result.top_prediction.confidence * 100)} percent`}>
          <span style={{ width: `${result.top_prediction.confidence * 100}%` }} />
        </div>
      )}
      {result.top3?.length > 0 && !isOutOfDomain && (
        <div className="top-three">
          <h3>Top 3 predictions</h3>
          {result.top3.map((prediction) => (
            <div className="prediction-row" key={prediction.species}>
              <span>{prediction.species}</span>
              <span>{Math.round(prediction.confidence * 100)}%</span>
            </div>
          ))}
        </div>
      )}
      {result.species_info && !isOutOfDomain && (
        <div className="species-info">
          <h3>{result.species_info.display_name}</h3>
          <p className="botanical">{result.species_info.botanical_name}</p>
          <p>{result.species_info.description}</p>
          <h4>Sources</h4>
          <ul>
            {result.species_info.sources.map((source) => (
              <li key={`${source.title}-${source.url}`}>
                <a href={source.url} target="_blank" rel="noreferrer">{source.title}</a>
                <span> · {source.attribution} · approved by {source.approved_by}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
