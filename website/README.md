# nops website (Astro + Starlight)

This prototype is separate from the existing MkDocs site and does not replace or modify it.

## Requirements

- Node.js 20.3 or newer
- npm

## Develop

```bash
cd website
npm install
npm run dev
```

## Build and preview

```bash
npm run build
npm run preview
```

The static site is generated in `dist/`. Astro uses `base: '/nops/'` and `site: 'https://abelsr.github.io'` for the GitHub Pages project URL; internal links and splash actions use the `/nops/` prefix.
