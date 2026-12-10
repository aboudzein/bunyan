import { getCollection, type CollectionEntry } from 'astro:content';
import { withBase } from '../consts';

export type Lang = 'en' | 'ar';
export type GlossaryEntry = CollectionEntry<'glossary'>;

export const SITE_ORIGIN = 'https://bunyan.craftnotes.dev';

export const MODULE_META: Record<
  string,
  { crateName: string; enPath: string; arPath?: string }
> = {
  mnemonic: {
    crateName: 'bunyan-mnemonic',
    enPath: withBase('/mnemonic/'),
  },
  ground: {
    crateName: 'bunyan-ground',
    enPath: withBase('/ground/'),
    arPath: withBase('/ar/ground/'),
  },
  revision: {
    crateName: 'bunyan-revision',
    enPath: withBase('/revision/'),
    arPath: withBase('/ar/revision/'),
  },
  compact: {
    crateName: 'bunyan-compact',
    enPath: withBase('/compact/'),
    arPath: withBase('/ar/compact/'),
  },
  wake: {
    crateName: 'bunyan-wake',
    enPath: withBase('/wake/'),
    arPath: withBase('/ar/wake/'),
  },
  focus: {
    crateName: 'bunyan-focus',
    enPath: withBase('/focus/'),
    arPath: withBase('/ar/focus/'),
  },
  perceive: {
    crateName: 'bunyan-perceive',
    enPath: withBase('/perceive/'),
    arPath: withBase('/ar/perceive/'),
  },
};

export async function getSortedGlossary(): Promise<GlossaryEntry[]> {
  const entries = await getCollection('glossary');
  const knownIds = new Set(entries.map((entry) => entry.id));

  for (const entry of entries) {
    for (const relatedId of entry.data.related) {
      if (!knownIds.has(relatedId)) {
        throw new Error(
          `Glossary entry "${entry.id}" references unknown related slug "${relatedId}"`,
        );
      }
    }
  }

  return entries.sort((a, b) => a.id.localeCompare(b.id));
}

export function toPublicGlossaryItem(entry: GlossaryEntry) {
  return {
    slug: entry.id,
    en: entry.data.en,
    ar: entry.data.ar,
    related: entry.data.related,
    modules: entry.data.modules,
    urls: {
      en: `${SITE_ORIGIN}${withBase(`/glossary/${entry.id}/`)}`,
      ar: `${SITE_ORIGIN}${withBase(`/ar/glossary/${entry.id}/`)}`,
    },
  };
}

export interface PopoverTermItem {
  slug: string;
  en: {
    title: string;
    short_intuition: string;
    real_life_example: string;
  };
  ar: {
    title: string;
    short_intuition: string;
    real_life_example: string;
  };
  urls: {
    en: string;
    ar: string;
  };
}

export function toPopoverPayload(
  entries: GlossaryEntry[],
): Record<string, PopoverTermItem> {
  const payload: Record<string, PopoverTermItem> = {};
  for (const entry of entries) {
    payload[entry.id] = {
      slug: entry.id,
      en: {
        title: entry.data.en.title,
        short_intuition: entry.data.en.short_intuition,
        real_life_example: entry.data.en.real_life_example,
      },
      ar: {
        title: entry.data.ar.title,
        short_intuition: entry.data.ar.short_intuition,
        real_life_example: entry.data.ar.real_life_example,
      },
      urls: {
        en: withBase(`/glossary/${entry.id}/`),
        ar: withBase(`/ar/glossary/${entry.id}/`),
      },
    };
  }
  return payload;
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function renderInlineFormatting(raw: string): string {
  return raw
    .split(/(`[^`]+`)/g)
    .map((segment) => {
      if (segment.startsWith('`') && segment.endsWith('`') && segment.length >= 2) {
        return `<code dir="ltr">${escapeHtml(segment.slice(1, -1))}</code>`;
      }
      return escapeHtml(segment)
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/\*([^*]+)\*/g, '<em>$1</em>');
    })
    .join('');
}

export function renderProseParagraphs(text: string): string[] {
  return text
    .trim()
    .split(/\n\s*\n/)
    .map((paragraph) => renderInlineFormatting(paragraph.trim()))
    .filter(Boolean);
}
