import * as readline from 'readline/promises';
import { stdin as input, stdout as output } from 'process';
import { ChromaClient } from "chromadb";
import { pipeline } from "@huggingface/transformers";
import OpenAI from 'openai';


const openai = new OpenAI({
  baseURL: 'http://localhost:8000/v1',
  apiKey: 'dummy' // vLLM doesn't check this
});

const SYSTEM_INSTRUCTION = `Answer the question based ONLY on the context below. If the answer is not in the context, say "I don't know."`;

const main = async () => {
  const extractor = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2",
     {
        dtype: "fp32",      // or "fp16", "q8" (quantized)
        device: "cuda"       // or "webgpu" if available
    }
  );



  const client = new ChromaClient({
    host: "localhost",
    port: 8001
  });


  const collection = await client.getOrCreateCollection({
    name: "bacteria",
    embeddingFunction: null,
    metadata: { "hnsw:space": "cosine" } // 384-dim, cosine similarity
  });



// After Steps 1-4 complete
  const rl = readline.createInterface({ input, output });

  console.log('RAG ready. Ask questions or type "quit" to exit.');

  while (true) {
    const userQuestion = await rl.question('\nQuestion: ');
  
    if (userQuestion.toLowerCase().trim() === 'quit') {
      break;
    }
  
    if (!userQuestion.trim()) {
      continue;
    }
  
  // Step 5: Embed question
    const questionVec = await extractor(
      [userQuestion], 
      { pooling: "mean", normalize: true }
    );
  
  // Step 5: Retrieve
    const results = await collection.query({
      queryEmbeddings: questionVec.tolist(),
      nResults: 3
    });
  
  // Step 6: Format context
    const context = results.documents[0].join('\n\n---\n\n');
  
  // Step 7: Build prompt (coming next)
    const prompt = `${SYSTEM_INSTRUCTION}

Context:
${context}

Question: ${userQuestion}`;

console.log('--before sending---');

    const completion = await openai.chat.completions.create({
      model: 'Qwen/Qwen2.5-14B-Instruct',
      messages: [{ role: 'user', content: prompt }],
      max_tokens: 512,
      temperature: 0.1
    });
console.log('--after sending---');

    const answer = completion.choices[0].message.content;
    console.log('Answer:', answer);
  
   

  }

  rl.close();
  console.log('Goodbye');
}


void main();

