/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import * as http from 'http';
import { Config } from '../config/config.js';
import { getErrorMessage } from './errors.js';
import {
  convertOpenAIRequestToGemini,
  convertOpenAIHistoryToGemini,
  convertGeminiStreamToOpenAI,
  createCompletionEndChunk,
  OpenAIRequest,
} from './openai_converter.js';
import { GeminiEventType } from '../core/turn.js';

export class OpenAICompatServer {
  private server: http.Server;
  private port: number;

  constructor(
    private config: Config,
    requestedPort: number = 8080,
  ) {
    this.port = requestedPort;
    this.server = http.createServer(this.handleRequest.bind(this));
  }

  start(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.server.listen(this.port, () => {
        console.log(
          `[OpenAI Compatible API] Server listening on http://localhost:${this.port}`,
        );
        console.log(
          `[OpenAI Compatible API] Endpoint: POST http://localhost:${this.port}/v1/chat/completions`,
        );
        resolve();
      });

      this.server.on('error', (error: NodeJS.ErrnoException) => {
        if (error.code === 'EADDRINUSE') {
          // Try next port
          this.port++;
          this.server.listen(this.port, () => {
            console.log(
              `[OpenAI Compatible API] Server listening on http://localhost:${this.port}`,
            );
            console.log(
              `[OpenAI Compatible API] Endpoint: POST http://localhost:${this.port}/v1/chat/completions`,
            );
            resolve();
          });
        } else {
          reject(error);
        }
      });
    });
  }

  stop(): void {
    this.server.close();
    console.log('[OpenAI Compatible API] Server stopped.');
  }

  getPort(): number {
    return this.port;
  }

  private async handleRequest(
    req: http.IncomingMessage,
    res: http.ServerResponse,
  ): Promise<void> {
    // Basic CORS headers
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'POST, GET, OPTIONS');
    res.setHeader(
      'Access-Control-Allow-Headers',
      'Content-Type, Authorization',
    );

    if (req.method === 'OPTIONS') {
      res.writeHead(204);
      res.end();
      return;
    }

    if (req.method !== 'POST') {
      res.writeHead(405, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'Method Not Allowed' }));
      return;
    }

    if (req.url !== '/v1/chat/completions') {
      res.writeHead(404, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'Not Found' }));
      return;
    }

    // We don't validate the key, just its presence for client compatibility.
    if (!req.headers.authorization) {
      res.writeHead(401, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'Authorization header is missing' }));
      return;
    }

    let body = '';
    req.on('data', (chunk: any) => {
      body += chunk.toString();
    });

    req.on('end', async () => {
      try {
        const openAIRequest: OpenAIRequest = JSON.parse(body);
        await this.handleChatCompletions(openAIRequest, res);
      } catch (e) {
        console.error('[OpenAI Compatible API] Error:', e);
        if (!res.writableEnded) {
          res.writeHead(500, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: getErrorMessage(e) }));
        }
      }
    });
  }

  private async handleChatCompletions(
    openAIRequest: OpenAIRequest,
    res: http.ServerResponse,
  ): Promise<void> {
    try {
      // Check if we have any messages
      if (!openAIRequest.messages || openAIRequest.messages.length === 0) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'No messages provided' }));
        return;
      }

      // Get history and current message
      const history = convertOpenAIHistoryToGemini(openAIRequest);
      const geminiRequest = convertOpenAIRequestToGemini(openAIRequest);

      const geminiClient = this.config.getGeminiClient();
      const chat = await geminiClient.getChat();
      
      // Set up chat history if there are previous messages
      if (history.length > 0) {
        await chat.setHistory(history);
      }

      // Always use streaming response as that's what the original design called for
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      });

      const abortController = new AbortController();
      const stream = await chat.sendMessageStream({
        message: geminiRequest,
        config: {
          abortSignal: abortController.signal,
        },
      });

      for await (const response of stream) {
        if (abortController.signal.aborted) {
          break;
        }
        
        // Extract text from the response
        const text = this.getResponseText(response);
        if (text) {
          const openAIChunk = convertGeminiStreamToOpenAI(
            text,
            openAIRequest.model,
          );
          res.write(openAIChunk);
        }
      }

      // Send completion signal
      const endChunk = createCompletionEndChunk(openAIRequest.model);
      res.write(endChunk);
      res.write('data: [DONE]\n\n');
      res.end();
    } catch (e) {
      console.error('[OpenAI Compatible API] Chat completion error:', e);
      if (!res.writableEnded) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: getErrorMessage(e) }));
      }
    }
  }

  private getResponseText(response: any): string | null {
    if (response.candidates && response.candidates.length > 0) {
      const candidate = response.candidates[0];
      if (
        candidate.content &&
        candidate.content.parts &&
        candidate.content.parts.length > 0
      ) {
        return candidate.content.parts
          .filter((part: any) => part.text)
          .map((part: any) => part.text)
          .join('');
      }
    }
    return null;
  }
} 