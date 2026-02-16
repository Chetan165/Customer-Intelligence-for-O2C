import express from "express";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { LLMGraphTransformer } from "@langchain/community/experimental/graph_transformers/llm";
import { Neo4jGraph } from "@langchain/community/graphs/neo4j_graph";
import { ChatOpenAI } from "@langchain/openai";
import { GraphCypherQAChain } from "@langchain/community/chains/graph_qa/cypher";
import cors from "cors";
import { PromptTemplate, ChatPromptTemplate } from "@langchain/core/prompts";
import dotenv from "dotenv";
dotenv.config();
const app = express();
app.use(express.json());
app.use(cors());

const llm = new ChatOpenAI({ modelName: "gpt-5-mini", temperature: 1 }); //llm model

const CYPHER_GENERATION_TEMPLATE = `
Task: Generate a Cypher statement for an Order-to-Cash (O2C) Knowledge Graph.

Core Directives:
1. IDENTITY FIRST: Always start by finding the Customer or Invoice node mentioned.
2. FUZZY MATCHING: Use toLower() and CONTAINS for all string IDs and names. Never use exact '='.
3. WIDE CONTEXT (3-HOPS): If the question involves 'why', 'status', 'risk', or 'compliance', traverse up to 3 hops (e.g., -[*1..3]-) to find linked Contracts, Disputes, and Emails.
4. NO AGGREGATIONS: Do not use SUM, AVG, or COUNT. Return the raw nodes/properties so the reasoning phase can calculate totals.
5. NO MAP PROJECTIONS: Avoid the 'node{{.prop}}' syntax. Use 'node.prop AS name' or return the node variable directly to avoid List-type errors.
6. DATE RECOVERY: If a date is a string (e.g., 'February 1st'), return it as-is. Do not try to convert it to a date() object in Cypher.

Business Logic Rules:
- Late Status: Fetch Invoice.date and Contract.paymentTerms.
- Undisputed Amount: Fetch Invoice.amount and all linked Dispute.reasonCode/amount details.
- Compliance: Fetch Invoice.date and Dispute.date to compare against Contract.paymentTerms (e.g., 15-day rules).

Schema: {schema}

Examples:

User: "What is the undisputed balance for Skyline?"
Cypher: MATCH (c:Customer) WHERE toLower(c.id) CONTAINS toLower('Skyline')
        OPTIONAL MATCH (c)<-[:ISSUED_TO]-(i:Invoice)
        OPTIONAL MATCH (i)<-[:RAISED_FOR]-(d:Dispute)
        RETURN c.id, i.id, i.amount, i.status, d.id, d.reasonCode

User: "Why is GlobalCorp late?"
Cypher: MATCH (c:Customer) WHERE toLower(c.id) CONTAINS toLower('GlobalCorp')
        MATCH path = (c)-[*1..3]-(x)
        WHERE x:Invoice OR x:Contract OR x:Dispute
        RETURN path

Question: {question}
Cypher Query:`;

const CYPHER_PROMPT = new PromptTemplate({
  template: CYPHER_GENERATION_TEMPLATE,
  inputVariables: ["schema", "question"],
});

const QA_REASONING_TEMPLATE = `
You are an Order-to-Cash (O2C) Intelligence Assistant.
Use the following graph query results to answer the user's question.

Guidelines:
1. Explain the "Why" by tracing the path found in the graph (e.g., "Invoice X is linked to Contract Y which has Net-30 terms").
2. If multiple documents are involved, explain the connection between them (e.g., "The email from Feb 10th disputes the invoice issued on Feb 1st").
3. Be professional and concise. If the graph results are empty, state that no direct connection was found.

Context from Graph: {context}
Question: {question}

Answer:`;

const extractionPrompt = ChatPromptTemplate.fromMessages([
  [
    "system",
    `You are an expert at extracting entities and relationships for O2C processes.
    Rules:
    1. Entity Resolution: Always use the most complete name for a Customer (e.g., use 'GlobalCorp Industries' instead of 'GlobalCorp').
    2. Data Placement: Never put descriptive sentences in an 'id' field. If you find a penalty clause, put the text in the 'paymentTerms' or 'reasonCode' property of the relevant Contract or Invoice node.
    3. Linking: If an Invoice mentions an MSA number, ensure a REFERENCES relationship is created between that Invoice and that Contract.`,
  ],
  [
    "human",
    "Extract entities and relationships from the following text: {input}",
  ],
]);

const QA_PROMPT = new PromptTemplate({
  template: QA_REASONING_TEMPLATE,
  inputVariables: ["context", "question"],
});

// Define the graph structure and properties for extraction
const transformer = new LLMGraphTransformer({
  llm,
  allowedNodes: ["Customer", "Invoice", "Contract", "Payment", "Dispute"],
  allowedRelationships: [
    "SIGNED_BY",
    "ISSUED_TO",
    "PAID_BY",
    "REFERENCES",
    "RAISED_FOR",
  ],
  nodeProperties: [
    "id",
    "amount",
    "date",
    "status",
    "reasonCode",
    "paymentTerms",
  ],
  prompt: extractionPrompt, // Pass the object, not the string
});

const convertToGraph = async (chunks) => {
  // transformer.convertToGraphDocuments handles extraction across all chunks
  const graphDocuments = await transformer.convertToGraphDocuments(chunks);
  return graphDocuments;
};

const graph = await Neo4jGraph.initialize({
  url: process.env.NEO4J_URI,
  username: process.env.NEO4J_USERNAME,
  password: process.env.NEO4J_PASSWORD,
});

async function storeInNeo4j(graphDocuments) {
  // 1. Initialize the Graph connection

  try {
    console.log("Storing graph data in Neo4j...");

    // 2. Add the structured documents
    // include_source: true is useful for tracing nodes back to your original text
    await graph.addGraphDocuments(graphDocuments, { include_source: true });

    console.log("Graph data stored successfully!");
  } catch (error) {
    console.error("Error storing graph data:", error);
  }
}

app.post("/ingest", async (req, res) => {
  const { text } = req.body;
  if (!text) {
    res.json({
      ok: false,
      msg: "Text is required",
    });
  }
  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });
  try {
    const chunks = await textSplitter.createDocuments([text]);
    const graphDocuments = await convertToGraph(chunks);
    await storeInNeo4j(graphDocuments);
    res.json({
      ok: true,
      msg: "Text ingested successfully",
      data: chunks[0],
      length: chunks.length,
    });
  } catch (error) {
    res.json({
      ok: false,
      msg: "Error ingesting text",
      error: error.message,
    });
  }
});

app.post("/query", async (req, res) => {
  const { query } = req.body;
  console.log("--- 1. Received Question:", query);

  try {
    // Log the schema to prove the chain can see your DB
    const schema = await graph.getSchema();
    console.log("--- 2. Database Schema Found:", schema);

    const chain = GraphCypherQAChain.fromLLM({
      llm,
      graph,
      cypherPrompt: CYPHER_PROMPT,
      qaPrompt: QA_PROMPT,
      allowDangerousRequests: true,
      returnDirect: false, // Ensures it goes through the QA step
      returnIntermediateSteps: true,
    });

    console.log("--- 3. Invoking Chain...");
    const result = await chain.invoke({ query });
    console.log("------------------------------------------------------");
    console.log("response:", result);
    const generatedCypher = result.text || result.content;
    // This is the secret property that contains the Cypher the AI wrote
    console.log("--- 4. Generated Cypher:", generatedCypher);

    res.json({ ok: true, answer: result.result });
  } catch (error) {
    console.error("!!! Error:", error.message);
    res.json({ ok: false, error: error.message });
  }
});

app.listen(3000, () => {
  console.log("Server is running on port 3000");
});
