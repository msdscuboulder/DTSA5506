import { NextResponse } from 'next/server';
import classNames from '@/lib/classNames.json';

// Convert NABirds class name to Audubon slug
// e.g., "0001_Black_footed_Albatross" -> "black-footed-albatross"
function toAudubonSlug(className: string): string {
  return className
    .replace(/^\d+_/, '') // Remove leading numbers
    .replace(/_/g, '-')   // Replace underscores with hyphens
    .toLowerCase();
}

// Common bird name mappings for cases where NABirds name differs from Audubon
const SLUG_OVERRIDES: Record<string, string> = {
  'american-three-toed-woodpecker': 'american-three-toed-woodpecker',
  'black-footed-albatross': 'black-footed-albatross',
  'laysan-albatross': 'laysan-albatross',
};

async function fetchAudubonImage(slug: string): Promise<string | null> {
  try {
    const url = `https://www.audubon.org/field-guide/bird/${slug}`;
    const response = await fetch(url, {
      headers: {
        'User-Agent': 'Mozilla/5.0 (compatible; BirdClassifier/1.0)',
      },
    });

    if (!response.ok) {
      return null;
    }

    const html = await response.text();

    // Try to find image URL in JSON-LD structured data
    const jsonLdMatch = html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/);
    if (jsonLdMatch) {
      try {
        const jsonLd = JSON.parse(jsonLdMatch[1]);
        // Look for image in mainEntity or image property
        if (jsonLd.mainEntity?.image?.url) {
          return jsonLd.mainEntity.image.url;
        }
        if (jsonLd.image?.url) {
          return jsonLd.image.url;
        }
      } catch {
        // JSON parse failed, try regex fallback
      }
    }

    // Fallback: look for og:image meta tag
    const ogImageMatch = html.match(/<meta property="og:image" content="([^"]+)"/);
    if (ogImageMatch) {
      return ogImageMatch[1];
    }

    // Fallback: look for media.audubon.org image URL
    const mediaMatch = html.match(/https:\/\/media\.audubon\.org\/[^"'\s]+\.jpg/);
    if (mediaMatch) {
      return mediaMatch[0];
    }

    return null;
  } catch (error) {
    console.error(`Failed to fetch Audubon image for ${slug}:`, error);
    return null;
  }
}

export async function GET() {
  // Pick a random bird from our class list
  const randomIndex = Math.floor(Math.random() * classNames.length);
  const className = classNames[randomIndex];

  // Convert to Audubon slug
  let slug = toAudubonSlug(className);
  if (SLUG_OVERRIDES[slug]) {
    slug = SLUG_OVERRIDES[slug];
  }

  // Format display name
  const displayName = className.replace(/^\d+_/, '').replace(/_/g, ' ');

  // Try to fetch the image
  const imageUrl = await fetchAudubonImage(slug);

  if (imageUrl) {
    return NextResponse.json({
      success: true,
      className,
      displayName,
      imageUrl,
      audubonUrl: `https://www.audubon.org/field-guide/bird/${slug}`,
      credit: 'Image courtesy of National Audubon Society',
    });
  }

  // If Audubon fetch failed, try a few more random birds
  for (let attempt = 0; attempt < 5; attempt++) {
    const retryIndex = Math.floor(Math.random() * classNames.length);
    const retryClassName = classNames[retryIndex];
    const retrySlug = toAudubonSlug(retryClassName);
    const retryImage = await fetchAudubonImage(retrySlug);

    if (retryImage) {
      const retryDisplayName = retryClassName.replace(/^\d+_/, '').replace(/_/g, ' ');
      return NextResponse.json({
        success: true,
        className: retryClassName,
        displayName: retryDisplayName,
        imageUrl: retryImage,
        audubonUrl: `https://www.audubon.org/field-guide/bird/${retrySlug}`,
        credit: 'Image courtesy of National Audubon Society',
      });
    }
  }

  // All attempts failed
  return NextResponse.json({
    success: false,
    error: 'Could not fetch a random bird image. Please try again.',
  });
}
