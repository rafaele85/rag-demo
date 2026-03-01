import * as fs from 'fs/promises';
import { pipeline, FeatureExtractionPipeline } from "@huggingface/transformers";
import { RootObject } from './schema';
import { ChromaClient } from "chromadb";

const client = new ChromaClient({
    host: "localhost",
    port: 8000
});


const collection = await client.getOrCreateCollection({
    name: "bacteria",
    embeddingFunction: null,
    metadata: { "hnsw:space": "cosine" } // 384-dim, cosine similarity
});




const embed = async (x: {context: string}, i: number, extractor: FeatureExtractionPipeline ) => {
    const response = await extractor( [x.context], { pooling: "mean", normalize: true } );

    const list = response.tolist()[0];

    return {
      text: x.context,
      id: `bacteria_${i}`,
      metadata: {paragraphIndex: i},
      embeddings: list,
    };
};

const main = async () => {
  const f = await fs.readFile("data/train-v2.0.json");
  const json = JSON.parse(String(f)) as RootObject;
  const article = json.data.find(x => x.title === 'Bacteria')?.paragraphs.filter(x => Boolean(x.context.trim()));

  const extractor = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2",
     {
        dtype: "fp32",      // or "fp16", "q8" (quantized)
        device: "cuda"       // or "webgpu" if available
    }
  );

  const BATCH_SIZE = 32;
  const results = [];

  for (let i = 0; i < article.length; i += BATCH_SIZE) {
    const batch = article.slice(i, i + BATCH_SIZE);
    const batchResults = await Promise.all(
        batch.map((x, idx) => embed(x, i + idx, extractor))
    );
    results.push(...batchResults);
  }


  const ids = results.map(x => x.id);
  const embeddings = results.map(x => x.embeddings);
  const metadatas = results.map(x => x.metadata);
  const documents = results.map(x => x.text);

  await collection.add({
    ids,
    embeddings,
    metadatas,
    documents
  });

  const count = await collection.count();
  console.log(`Stored ${count} chunks`);
};

void main();

export {}

