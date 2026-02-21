import { ChatOpenAI } from "@langchain/openai";
import { initializeAgentExecutorWithOptions } from "langchain/agents";
import { Tool } from "langchain/tools";
import { ReActStep } from "./types";

// Rate limiting configuration
const RATE_LIMIT = {
  maxRequests: 10,
  windowMs: 60000, // 1 minute
  requests: [] as number[],
};

// Cache for storing recent results
const CACHE = new Map<string, { result: any; timestamp: number }>();
const CACHE_TTL = 5 * 60 * 1000; // 5 minutes

function checkRateLimit() {
  const now = Date.now();
  RATE_LIMIT.requests = RATE_LIMIT.requests.filter(
    (time) => now - time < RATE_LIMIT.windowMs
  );
  
  if (RATE_LIMIT.requests.length >= RATE_LIMIT.maxRequests) {
    throw new Error("Rate limit exceeded. Please try again later.");
  }
  
  RATE_LIMIT.requests.push(now);
}

function getCachedResult(question: string) {
  const cached = CACHE.get(question);
  if (cached && Date.now() - cached.timestamp < CACHE_TTL) {
    return cached.result;
  }
  return null;
}

export async function reactAgent(
  question: string,
  tools: Tool[],
  onStep: (step: ReActStep) => void
) {
  // Input validation
  if (!question?.trim()) {
    throw new Error("Question cannot be empty");
  }
  
  if (question.length > 500) {
    throw new Error("Question is too long. Please limit to 500 characters.");
  }

  // Check rate limit
  checkRateLimit();

  // Check cache
  const cachedResult = getCachedResult(question);
  if (cachedResult) {
    onStep({
      thought: "Retrieved from cache",
      finalAnswer: cachedResult.output,
    });
    return cachedResult;
  }

  const apiKey = import.meta.env.VITE_OPENAI_API_KEY;
  if (!apiKey) {
    throw new Error("VITE_OPENAI_API_KEY environment variable is required");
  }

  try {
    const model = new ChatOpenAI({
      temperature: 0,
      modelName: "gpt-4o-mini",
      openAIApiKey: apiKey,
      maxTokens: 500, // Limit response length
      maxRetries: 2, // Limit retries on failure
      timeout: 10000, // 10 second timeout
    });

    const executor = await initializeAgentExecutorWithOptions(tools, model, {
      agentType: "structured-chat-zero-shot-react-description",
      verbose: true,
      returnIntermediateSteps: true,
      maxIterations: 3, // Prevent infinite loops
      earlyStoppingMethod: "generate", // Stop if no progress is made
    });

    const result = await executor.call({
      input: question,
      callbacks: [
        {
          handleAgentAction(action) {
            // Validate tool inputs
            if (action.toolInput && typeof action.toolInput === 'string' && 
                action.toolInput.length > 100) {
              throw new Error("Tool input too long");
            }
            
            onStep({
              thought: action.log,
              action: action.tool,
              actionInput: action.toolInput,
            });
          },
          handleToolEnd(output) {
            onStep({
              observation: output.output,
            });
          },
        },
      ],
    });

    // Cache the result
    CACHE.set(question, { result, timestamp: Date.now() });

    onStep({
      thought: "I have gathered all the information.",
      finalAnswer: result.output,
    });

    return result;
  } catch (error) {
    // Error handling
    console.error("Agent error:", error);
    onStep({
      thought: "An error occurred",
      finalAnswer: "I apologize, but I encountered an error. Please try again or rephrase your question.",
    });
    throw error;
  }
}