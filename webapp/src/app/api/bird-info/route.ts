import { NextRequest, NextResponse } from 'next/server';

// Optional LLM integration for bird facts
// Set these environment variables to enable:
//   LLM_URL - OpenAI-compatible chat completions endpoint
//   LLM_MODEL - Model name (e.g., 'gpt-3.5-turbo')
//   LLM_API_KEY - API key for authentication
const LLM_URL = process.env.LLM_URL;
const MODEL = process.env.LLM_MODEL || 'gpt-3.5-turbo';
const API_KEY = process.env.LLM_API_KEY;

// Sanitize bird name to prevent prompt injection
function sanitizeBirdName(name: string): string {
  // Only allow alphanumeric, spaces, hyphens, and apostrophes (for names like "Clark's Nutcracker")
  return name
    .replace(/[^a-zA-Z0-9\s\-']/g, '')
    .slice(0, 100) // Limit length
    .trim();
}

export async function POST(request: NextRequest) {
  try {
    // Check if LLM is configured
    if (!LLM_URL || !API_KEY) {
      return NextResponse.json({
        info: 'Bird information feature is not configured. Set LLM_URL and LLM_API_KEY environment variables to enable.',
        disabled: true
      });
    }

    const { birdName } = await request.json();

    if (!birdName || typeof birdName !== 'string') {
      return NextResponse.json(
        { error: 'No bird name provided' },
        { status: 400 }
      );
    }

    const sanitizedName = sanitizeBirdName(birdName);
    if (!sanitizedName) {
      return NextResponse.json(
        { error: 'Invalid bird name' },
        { status: 400 }
      );
    }

    const systemPrompt = `You are a knowledgeable ornithologist. Provide brief, interesting facts about birds. Keep responses to 2-3 sentences. Include distinctive features and where the bird lives/can be commonly seen. Only respond with factual bird information.`;

    const userPrompt = `Tell me about the ${sanitizedName}. What makes it interesting and where can it commonly be seen?`;

    const response = await fetch(LLM_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${API_KEY}`,
      },
      body: JSON.stringify({
        model: MODEL,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userPrompt }
        ],
        max_tokens: 200,
        temperature: 0.7,
        stream: false,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      console.error('LLM error:', errorText);
      return NextResponse.json(
        { error: 'Failed to get bird information' },
        { status: 500 }
      );
    }

    const data = await response.json();
    const content = data.choices?.[0]?.message?.content || 'No information available.';

    return NextResponse.json({ info: content });

  } catch (error) {
    console.error('Bird info error:', error);
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to get bird info' },
      { status: 500 }
    );
  }
}
