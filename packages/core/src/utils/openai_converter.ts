/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { Content, Part } from '@google/genai';

// Define PartListUnion type locally since @google/genai might not export it
export type PartListUnion = Part[];

// Simplified OpenAI request and response types for our purpose
export interface OpenAIRequest {
  model: string;
  messages: Array<{
    role: 'system' | 'user' | 'assistant';
    content: string;
  }>;
  stream?: boolean;
}

export interface OpenAIStreamChoice {
  index: number;
  delta: {
    content?: string;
    role?: 'assistant';
  };
  finish_reason: string | null;
}

export interface OpenAIStreamResponse {
  id: string;
  object: 'chat.completion.chunk';
  created: number;
  model: string;
  choices: OpenAIStreamChoice[];
}

/**
 * Converts an OpenAI-compatible chat request to Gemini's PartListUnion format.
 * @param openAIRequest The incoming OpenAI request body.
 * @returns A PartListUnion for the current message.
 */
export function convertOpenAIRequestToGemini(
  openAIRequest: OpenAIRequest,
): PartListUnion {
  const lastMessage = openAIRequest.messages[openAIRequest.messages.length - 1];
  // Return only the current message's content as parts array
  return [{ text: lastMessage.content }];
}

/**
 * Converts OpenAI messages to Gemini Content format for history.
 * @param openAIRequest The incoming OpenAI request body.
 * @returns An array of Content objects for chat history.
 */
export function convertOpenAIHistoryToGemini(
  openAIRequest: OpenAIRequest,
): Content[] {
  return openAIRequest.messages.slice(0, -1).map((msg) => {
    // Map OpenAI roles to Gemini roles ('assistant' -> 'model')
    const role = msg.role === 'assistant' ? 'model' : 'user';
    return {
      role,
      parts: [{ text: msg.content }],
    };
  });
}

/**
 * Converts a Gemini stream chunk (text content) to an OpenAI-compatible stream chunk.
 * @param textContent The text content from the Gemini stream.
 * @param modelName The model name to include in the response.
 * @returns A formatted string for Server-Sent Events (SSE).
 */
export function convertGeminiStreamToOpenAI(
  textContent: string,
  modelName: string,
): string {
  if (!textContent) {
    return '';
  }

  const chunk: OpenAIStreamResponse = {
    id: `chatcmpl-${Date.now()}`,
    object: 'chat.completion.chunk',
    created: Math.floor(Date.now() / 1000),
    model: modelName,
    choices: [
      {
        index: 0,
        delta: {
          content: textContent,
        },
        finish_reason: null, // Streaming is ongoing
      },
    ],
  };

  return `data: ${JSON.stringify(chunk)}\n\n`;
}

/**
 * Creates the final completion chunk to signal end of stream.
 * @param modelName The model name to include in the response.
 * @returns A formatted string for Server-Sent Events (SSE).
 */
export function createCompletionEndChunk(modelName: string): string {
  const chunk: OpenAIStreamResponse = {
    id: `chatcmpl-${Date.now()}`,
    object: 'chat.completion.chunk',
    created: Math.floor(Date.now() / 1000),
    model: modelName,
    choices: [
      {
        index: 0,
        delta: {},
        finish_reason: 'stop',
      },
    ],
  };

  return `data: ${JSON.stringify(chunk)}\n\n`;
} 