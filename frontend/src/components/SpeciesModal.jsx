export function SpeciesModal({ species, onClose }) {
  if (!species) return null
  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section className="modal" role="dialog" aria-modal="true" aria-labelledby="species-title" onClick={(event) => event.stopPropagation()}>
        <button className="close-button" type="button" onClick={onClose} aria-label="Close supported species">×</button>
        <p className="eyebrow">Reference list</p>
        <h2 id="species-title">Supported species</h2>
        <div className="species-list">
          {species.map((item) => (
            <article key={item.species}>
              <h3>{item.display_name}</h3>
              <p>{item.species} · {item.botanical_name}</p>
            </article>
          ))}
        </div>
      </section>
    </div>
  )
}
