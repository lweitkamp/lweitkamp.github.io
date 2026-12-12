# Minimal static site

The homepage and archive are standalone HTML, generated with Python's standard library. No Quarto, JavaScript, framework, or third-party assets are used by either page. The CSS is inlined to avoid a separate request.

## Add a note

1. Place an HTML article at `posts/<slug>/index.html`.
2. Add its title, ISO publication date, and URL to `site-source/notes.json`.
3. Run `python3 site-source/build.py` from the repository root.
4. Commit the article, manifest, and generated indexes. The home page always contains the latest three notes; the archive contains every listed note.

Only the four articles linked by the previous homepage are listed. Other historical article URLs are retained but are not newly promoted. The existing published article HTML and its dependencies are untouched, so technical figures, equations, and links keep working. They can be migrated independently to lightweight static HTML/MathML.

## Typography

The heading stack uses locally installed Rak Dudok (Richard Keijzer) with a system fallback. The font has not been redistributed because its public web-hosting licence could not be verified. Once permission is established, add a self-hosted WOFF2 source to the @font-face declaration in `site-source/index.css` and regenerate. Prefer a small subset and `font-display: swap`.

## Deployment

This branch is based on the existing `gh-pages` branch to preserve article URLs and assets. Merge into `gh-pages` to replace the published indexes if GitHub Pages is configured to publish that branch. Do not run the old Quarto publishing workflow afterward, since it could overwrite the static pages. The old source branch remains unchanged.
