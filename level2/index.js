import express from "express";
import dotenv from "dotenv";
import { ChatGoogle } from "@langchain/google/node";
import { TavilySearch } from "@langchain/tavily";
import { createAgent, tool } from "langchain";
import { z } from "zod";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { StateGraph, MessagesAnnotation } from "@langchain/langgraph";

dotenv.config();
const app = express();
app.use(express.json());
const PORT = Number(process.env.PORT) || 3000;


// ==========================================
// GEMINI MODEL
// ==========================================

const model = new ChatGoogle({
  model: "gemini-3.5-flash",
});


// ==========================================
// TOOL 1: TAVILY SEARCH
// ==========================================

const tavilySearch = new TavilySearch({
  maxResults: 5,
  topic: "general",
});


// ==========================================
// CHAT 1: BASIC GEMINI CHAT
// ==========================================

app.post("/chat1", async (req, res) => {
  try {
    const { message } = req.body;

    const response = await model.invoke([
      ["human", message],
    ]);

    res.json({
      response: response.text,
    });

  } catch (error) {
    console.error(error);

    res.status(500).json({
      error: "Something went wrong",
    });
  }
});


// ==========================================
// TOOL 2: ADDITION
// ==========================================

const tool2 = tool(
  ({ a, b }) => {

    return a + b;

  },
  {
    name: "addition",

    description:
      "Use this tool whenever the user asks to add, sum, or calculate the addition of two numbers.",

    schema: z.object({
      a: z.number(),
      b: z.number(),
    }),
  }
);


// ==========================================
// TOOL 3: SEND EMAIL (DEMO)
// ==========================================

const tool3 = tool(
  ({ email, content }) => {

    return `Demo: Email to ${email} with content: ${content}`;

  },
  {
    name: "send_email",

    description:
      "Use this tool when the user asks to send an email.",

    schema: z.object({
      email: z.string().email(),
      content: z.string(),
    }),
  }
);


// ==========================================
// LANGCHAIN AGENT
// ==========================================

const agent = createAgent({
  model,

  tools: [
    tavilySearch,
    tool2,
    tool3,
  ],

  systemPrompt: `
    You are a helpful AI assistant.

    If the user asks to add or sum two numbers,
    you MUST use the addition tool.

    Do not calculate addition yourself.

    Use Tavily whenever the user asks for web searches.

    The send_email tool is currently a demo.
    Never claim that a real email has been sent.
  `,
});


// ==========================================
// CHAT 2: LANGCHAIN AGENT
// ==========================================

app.post("/chat2", async (req, res) => {
  try {
    const { message } = req.body;

    const result = await agent.invoke({
      messages: [
        {
          role: "user",
          content: message,
        },
      ],
    });

    console.log(result.messages);

    const answer = result.messages.at(-1).content;

    res.json({
      response: answer,
    });

  } catch (error) {
    console.error(error);

    res.status(500).json({
      error: "Something went wrong",
    });
  }
});


// ==========================================
// LANGGRAPH IMPLEMENTATION
// ==========================================

// All available tools

const tools = [
  tavilySearch,
  tool2,
  tool3,
];


// Tool Node

const toolNode = new ToolNode(tools);


// Model with bound tools

const modelForLangGraph = new ChatGoogle({
  model: "gemini-3.5-flash-lite",
}).bindTools(tools);


// ==========================================
// AGENT NODE
// ==========================================

const agentForLangGraph = async (state) => {

  const result = await modelForLangGraph.invoke(
    state.messages
  );

  return {
    messages: [result],
  };

};


// ==========================================
// CONDITIONAL EDGE
// ==========================================

const shouldContinue = (state) => {

  const lastMessage = state.messages.at(-1);
  console.log(state.messages)

  if (lastMessage.tool_calls?.length > 0) {

    return "tool_node";

  }

  return "__end__";

};


// ==========================================
// BUILD STATE GRAPH
// ==========================================

const graph = new StateGraph(MessagesAnnotation)

  .addNode("agent", agentForLangGraph)

  .addNode("tool_node", toolNode)

  .addEdge("__start__", "agent")

  .addConditionalEdges("agent", shouldContinue)

  .addEdge("tool_node", "agent")

  .compile();


// ==========================================
// CHAT 3: LANGGRAPH AGENT
// ==========================================

app.post("/chat3", async (req, res) => {

  try {

    const { prompt } = req.body;

    const result = await graph.invoke({

      messages: [
        {
          role: "user",
          content: prompt,
        },
      ],

    });

    // console.log(result.messages);

    return res.json({

      response: result.messages.at(-1).content,

    });

  } catch (error) {

    console.error(error);

    return res.status(500).json({

      error: "Something went wrong",

    });

  }

});


// ==========================================
// START SERVER
// ==========================================

app.listen(PORT, () => {

  console.log(`Server is running on port ${PORT}`);

});
