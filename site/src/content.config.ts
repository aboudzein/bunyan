import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const modules = defineCollection({
  loader: glob({ pattern: '**/*.{md,mdx}', base: './src/content/modules' }),
  schema: z.object({
    title: z.string(),
    crateName: z.string(),
    description: z.string().max(240),
    date: z.coerce.date(),
    updated: z.coerce.date().optional(),
    status: z.enum(['live', 'planned']).default('live'),
    repoPath: z.string(),
  }),
});

export const collections = { modules };
