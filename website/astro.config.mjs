import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  markdown: { remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex] },
  site: 'https://abelsr.github.io',
  base: '/nops/',
  integrations: [starlight({
    title: 'nops',
    description: 'Neural operators and physics-informed learning, made approachable.',
    logo: { src: './src/assets/nops.png', alt: 'nops neural-network logo' },
    expressiveCode: { themes: ['github-dark', 'github-light'] },
    social: { github: 'https://github.com/abelsr/nops' },
    customCss: ['./src/styles/custom.css', 'katex/dist/katex.min.css'],
    sidebar: [
      { label: 'Overview', items: [{ label: 'Welcome', link: '/' }] },
      { label: 'Get started', items: [
        { label: 'Installation', link: '/installation/' },
        { label: 'Quick start', link: '/quickstart/' },
        { label: 'Training a model', link: '/training/' },
        { label: 'AI agent prompt', link: '/ai-agents/' },
      ] },
      { label: 'Explore', items: [
        { label: 'Models', link: '/models/' },
        { label: 'Data & losses', link: '/data-and-losses/' },
        { label: 'Physics-informed learning', link: '/physics/' },
        { label: 'API reference', link: '/api/' },
      ] },
    ],
  })],
});
