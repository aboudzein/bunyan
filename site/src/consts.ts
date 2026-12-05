export const SITE = {
  title: 'Bunyan — بُنيان',
  shortTitle: 'Bunyan',
  arabicTitle: 'بُنيان',
  description:
    'Modular research-grade Rust building blocks — built stone upon stone for a human to read, study, and compose.',
  author: 'aboudzein',
  github: 'https://github.com/aboudzein/bunyan',
  blog: 'https://aboudzein.github.io',
  basePath: '/bunyan',
};

export function withBase(path: string): string {
  const clean = path.startsWith('/') ? path : `/${path}`;
  return `${SITE.basePath}${clean}`;
}
