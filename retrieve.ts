import * as readline from 'readline/promises';
import * as process from 'process';
import { ChromaClient } from "chromadb";
import { pipeline } from "@huggingface/transformers";


const client = new ChromaClient({
    host: "localhost",
    port: 8000
});


const collection = await client.getOrCreateCollection({
    name: "bacteria",
    embeddingFunction: null,
    metadata: { "hnsw:space": "cosine" } // 384-dim, cosine similarity
});




const repl = async () => {

  const extractor = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2",
     {
        dtype: "fp32",      // or "fp16", "q8" (quantized)
        device: "cuda"       // or "webgpu" if available
    }
  );



  const rl = readline.createInterface({input: process.stdin, output: process.stdout});

  while (true) {
    let q = await rl.question('>');
    q = q.trim();
    if (q.toLowerCase() === 'quit') {
      rl.close();
      break;
    }	  
    if (!q) {
      continue;
    }

    const questionVec = await extractor(
   	 [q],
	 { pooling: "mean", normalize: true }
    );


    const results = await collection.query({
      queryEmbeddings: questionVec.tolist(),
      nResults: 3
    });

    const documents = results.documents[0];
    const distances = results.distances[0];
    const pairs = documents.map((doc, idx) => distances[idx] + ': ' +  doc);
    const context = pairs.join('\n\n---\n\n');    
    console.log(context);
  }

  rl.close();
};

void repl();

